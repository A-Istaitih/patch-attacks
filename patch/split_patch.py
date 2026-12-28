"""Phase 5: verify a patch instance by splitting patch pixels, with alpha-beta-CROWN on each piece.

    python patch/split_patch.py --net mnist_6_100 --img 2 --n 4 \
        --heuristic sens --node-timeout 10 --timeout 120 --out results/split.csv

Outer loop (outside alpha-beta-CROWN, as in PLAN.md Phase 5). A node is a sub-box of the
patch: each patch pixel ranges over [lo, hi] within [0, 1]; pixels outside stay fixed to x.

  1. Root: the full alpha-beta-CROWN pipeline (PGD attack, alpha-CROWN, beta-CROWN BaB over
     ReLUs) on the whole patch, with a short budget (--root-timeout). Done if it decides.
  2. Otherwise split. Every node first gets a CROWN bound (milliseconds); lb > 0 closes it.
  3. Nodes shallower than --split-depth are split without calling the full verifier.
     Deeper nodes get alpha-beta-CROWN (no PGD: the root already attacked a superset)
     with --node-timeout; if that does not decide them, they are split again.
  A counterexample found in any node lies in the patch region, so the instance is falsified.
  The instance is verified when every leaf is closed. Total wall clock <= --timeout.

Split choice (--heuristic); both cut a pixel's range at its midpoint:
  middle  round robin over the patch pixels, starting from the patch centre.
  sens    CROWN sensitivity: the worst margin's lower bound is sum_i A_i x_i + b, so split the
          pixel with the largest |A_i| * (hi_i - lo_i) ("use the verifier's gradient").

All alpha-beta-CROWN calls run in this process (no per-node interpreter start-up).

outputs:  split_patch.py (through hard_set.sh, lines 17+)
"""

# Standard library: command-line options, output capture, CSV files, text buffers, paths,
# saved Python objects, interpreter settings and timing.
import argparse
import contextlib
import csv
import io
import os
import pickle
import sys
import time

# Installed packages: PyTorch and the YAML (config file) reader.
import torch
import yaml

# Let Python find the other files of this folder (common.py, patch_data.py).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ABCROWN_DIR, CONFIG_DIR, PATCH_DIR, center_position,  # noqa: E402
                    use_abcrown_imports)

# alpha-beta-CROWN uses relative paths, so its folder must be importable and also be the
# current folder. This has to happen before the imports below.
use_abcrown_imports()
os.chdir(ABCROWN_DIR)
import arguments  # noqa: E402
from abcrown import ABCROWN  # noqa: E402
from patch_data import load_mnist_eran, patch_mask  # noqa: E402
import model_defs  # noqa: E402

# Column names of the output CSV file.
FIELDS = ['net', 'img', 'label', 'N', 'row', 'col', 'method', 'result', 'time',
          'nodes', 'crown_closed', 'bab_closed', 'bab_calls', 'max_depth',
          'root_timeout', 'split_depth', 'node_timeout', 'timeout']

""" Loads the network from patch/configs/<net>.yaml and the .pth. Handles the state_dict being a list."""
def load_model(net):
    # Read the network's config file into a dictionary.
    with open(os.path.join(CONFIG_DIR, f'{net}.yaml')) as f:
        cfg = yaml.safe_load(f)
    # getattr(module, "name") looks up a function by its name; the last () calls it,
    # which builds the network with untrained weights.
    model = getattr(model_defs, cfg['model']['name'])()
    # sd = "state dict": the trained weights. Some files wrap them in a dict or a list, so unwrap.
    sd = torch.load(os.path.join(ABCROWN_DIR, cfg['model']['path']), map_location='cpu')
    sd = sd.get('state_dict', sd) if isinstance(sd, dict) else sd
    if isinstance(sd, list):
        sd = sd[0]
    # Put the trained weights into the network.
    model.load_state_dict(sd)
    # eval() switches the network from training mode to prediction mode.
    return model.eval(), cfg


class Bounder:
    """CROWN on a sub-box (unnormalized pixel bounds lo, hi) for the worst margin f_y - f_k.

    bound() returns (worst lower bound, #unstable ReLUs, #ReLUs, A) where A is the linear
    coefficient of the worst margin's lower bound w.r.t. each pixel (in [0, 1] pixel units).
    """

    # __init__ runs when an object is created: Bounder(model, cfg).
    # "self" is the object itself; self.something is stored in it for later use.
    def __init__(self, model, cfg):
        from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
        self.BoundedTensor, self.Ptb = BoundedTensor, PerturbationLpNorm
        self.mean, self.std = cfg['data']['mean'][0], cfg['data']['std'][0]
        # Wrap the network so that auto_LiRPA can compute bounds on its outputs.
        # The zero image only shows it the input shape.
        self.lirpa = BoundedModule(model, torch.zeros(1, 1, 28, 28), device='cpu')

    def bound(self, lo, hi, label):
        norm = lambda t: (t - self.mean) / self.std
        # Each of the 9 rows of C describes one margin: +1 for the correct digit, -1 for a wrong
        # digit k. So row * outputs = f_label - f_k, which is positive when the label wins.
        C = torch.zeros(1, 9, 10)
        for j, k in enumerate(k for k in range(10) if k != label):
            C[0, j, label], C[0, j, k] = 1.0, -1.0
        # The input: the middle of the box, together with its lower and upper limits.
        x = self.BoundedTensor(norm((lo + hi) / 2), self.Ptb(x_L=norm(lo), x_U=norm(hi)))
        # Internal names of the input and output, needed to ask for the coefficients A.
        name, out = self.lirpa.input_name[0], self.lirpa.output_name[0]
        # lb = guaranteed lower bound of each margin. "_" is a value we ignore (the upper bound).
        lb, _, A = self.lirpa.compute_bounds(x=(x,), C=C, method='CROWN', bound_upper=False,
                                             return_A=True, needed_A_dict={out: [name]})
        # Count the unstable ReLUs: the input can be negative or positive, so the ReLU may be
        # off or on. These are what makes verification hard.
        unstable = total = 0
        for relu in self.lirpa.relus:
            # Lowest and highest possible value going into each ReLU of this layer.
            l, u = relu.inputs[0].lower, relu.inputs[0].upper
            unstable += int(((l < 0) & (u > 0)).sum())
            total += l.numel()
        # Coefficients of the lower bound: how strongly each pixel influences each margin.
        lA = A[out][name]['lA'][0]
        # argmin gives the position of the smallest value: the wrong digit closest to winning.
        worst = int(lb[0].argmin())
        # Dividing by std converts the coefficients back to [0, 1] pixel units.
        return float(lb[0].min()), unstable, total, lA[worst] / self.std


def run_node(cfg_path):
    """One in-process alpha-beta-CROWN call. Returns (status, seconds, domains)."""
    # Catch everything alpha-beta-CROWN prints in a text buffer, to keep the terminal clean.
    buf = io.StringIO()
    start = time.time()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        ABCROWN(args=['--config', cfg_path]).main()
    # It writes its answer to a pickle file (a saved Python object); read it back.
    pkl = arguments.Config['general']['results_file']
    with open(pkl, 'rb') as f:
        out = pickle.load(f)
    # [-1] is the last item, and its [0] is the status text, e.g. "safe" or "unsafe".
    status = out['results'][-1][0] if out['results'] else 'unknown'
    # Number of sub-problems explored by branch and bound (0 if it was not needed).
    domains = sum(r[2] for r in out['bab_ret']) if out['bab_ret'] else 0
    return status, time.time() - start, domains


# Cut the box in two halves along pixel i. Returns (lower half, upper half).
def split_box(lo, hi, i):
    # flatten() turns the image into one long list of 784 pixels, so i is a single number.
    mid = (lo.flatten()[i] + hi.flatten()[i]) / 2
    # clone() makes a copy, so the original box is not changed.
    hi_l, lo_r = hi.clone().flatten(), lo.clone().flatten()
    # Lower half: pixel i goes up to mid. Upper half: pixel i starts at mid.
    hi_l[i], lo_r[i] = mid, mid
    # view_as() gives the flat list its image shape back.
    return (lo, hi_l.view_as(hi)), (lo_r.view_as(lo), hi)


# Solve one instance: is the network safe for this image with this patch?
def solve(args, net, img, n, row, col, heuristic):
    model, base_cfg = load_model(net)
    X, Y = load_mnist_eran()
    x, label = X[img:img + 1], Y[img]
    mask = patch_mask(n, row, col)
    # Positions (0-783) of the pixels inside the patch.
    pix = [int(i) for i in torch.nonzero(mask.flatten()).flatten()]
    # fixed order for 'middle': distance from the patch centre
    cr, cc = row + (n - 1) / 2, col + (n - 1) / 2
    # Position i is at row i // 28 and column i % 28 (% is the remainder). Sort by distance.
    order = sorted(pix, key=lambda i: ((i // 28 - cr) ** 2 + (i % 28 - cc) ** 2, i))
    bounder = Bounder(model, base_cfg)

    # Folder for the temporary files of this instance.
    work = os.path.join(args.work, f'{net}_img{img}_N{n}_{heuristic}')
    os.makedirs(work, exist_ok=True)
    box_path, pkl = os.path.join(work, 'box.pt'), os.path.join(work, 'out.pkl')
    loader = os.path.join(PATCH_DIR, 'patch_data.py')

    # A function inside a function: it can use x, label, args, ... of solve() directly.
    # This one runs the full verifier on the box [lo, hi] for at most "budget" seconds.
    def abcrown(lo, hi, budget, attack):
        torch.save({'x': x, 'lo': lo, 'hi': hi, 'label': label}, box_path)
        # Writing to YAML and reading back makes an independent copy, so base_cfg is not changed.
        cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
        cfg['general'].update({'device': args.device, 'results_file': pkl})
        if args.batch_size:
            cfg['solver']['batch_size'] = args.batch_size
        # Tell the verifier to load our saved box through patch_box() in patch_data.py.
        cfg['data']['dataset'] = f'Customized("{loader}", "patch_box", path="{box_path}")'
        cfg['bab']['timeout'] = float(budget)
        if not attack:
            # the root already ran the full PGD attack on the whole box, a superset of this one
            cfg['attack']['pgd_order'] = 'skip'
        cfg_path = os.path.join(work, 'node.yaml')
        with open(cfg_path, 'w') as f:
            yaml.safe_dump(cfg, f)
        return run_node(cfg_path)

    # Decide which pixel to split next.
    def choose(lo, hi, A):
        if heuristic == 'sens':
            # Score = influence of the pixel times the width of its range.
            s = (A.abs() * (hi - lo)[0]).flatten()
            # ~ means "not": pixels outside the patch get -1, so they are never chosen.
            s[~mask.flatten()] = -1
            return int(s.argmax())
        widths = (hi - lo).flatten()
        # Skip pixels whose range is already practically a single value.
        cands = [p for p in order if widths[p] > 1e-6]
        # round robin: the widest pixel (split the fewest times); ties -> fixed order
        return max(cands, key=lambda p: (widths[p], -order.index(p)))

    # Start the clock and build the full patch region: 0 to 1 inside, fixed outside.
    t0 = time.time()
    lo0 = torch.where(mask, torch.zeros_like(x), x)
    hi0 = torch.where(mask, torch.ones_like(x), x)
    # Counters that are written to the CSV at the end.
    stats = {'nodes': 0, 'crown_closed': 0, 'bab_closed': 0, 'bab_calls': 0, 'max_depth': 0}
    # Assume verified; this is changed below if we find a counterexample or run out of time.
    result = 'verified'

    # 1. root: the full pipeline (with PGD), on a short budget of 10s
    status, secs, _ = abcrown(lo0, hi0, min(args.root_timeout, args.timeout), attack=True)
    stats['bab_calls'] += 1
    if args.verbose:
        print(f'  root {status} {secs:.1f}s', flush=True)
    # Test "unsafe" first, because the word "unsafe" also contains "safe".
    if 'unsafe' in status:
        result = 'falsified'
    elif 'safe' in status:
        stats['bab_closed'] += 1
    # Not decided: split the patch and work through the pieces.
    else:
        stack = []
        _, _, _, A = bounder.bound(lo0, hi0, int(label))
        a, b = split_box(lo0, hi0, choose(lo0, hi0, A))
        # The stack is the to-do list of boxes: (lo, hi, depth). pop() takes the last one added.
        stack = [(b[0], b[1], 1), (a[0], a[1], 1)]  # depth-first
        # An empty list counts as False, so this loops until no box is left.
        while stack:
            # Seconds left before the time limit.
            left = args.timeout - (time.time() - t0)
            if left <= 1:
                result = 'timeout'
                break
            lo, hi, depth = stack.pop()
            stats['nodes'] += 1
            stats['max_depth'] = max(stats['max_depth'], depth)
            lb, unstable, _, A = bounder.bound(lo, hi, int(label))  # 2. cheap CROWN check to extract A and lb
            # Every margin is positive, so this box is proven safe; "continue" goes to the next box.
            if lb > 0:
                stats['crown_closed'] += 1
                continue
            if depth >= args.split_depth:  # 3. deep enough: full BaB on this piece
                status, secs, doms = abcrown(lo, hi, min(args.node_timeout, left), attack=False)
                stats['bab_calls'] += 1
                if args.verbose:
                    print(f'  node d={depth} lb={lb:.2f} unstable={unstable} {status} '
                          f'{secs:.1f}s domains={doms}', flush=True)
                # One counterexample is enough to answer "falsified"; "break" leaves the loop.
                if 'unsafe' in status:
                    result = 'falsified'
                    break
                if 'safe' in status:
                    stats['bab_closed'] += 1
                    continue
            # Still undecided: cut this box in two and add both halves to the to-do list.
            a, b = split_box(lo, hi, choose(lo, hi, A))
            stack += [(b[0], b[1], depth + 1), (a[0], a[1], depth + 1)]
    # **stats copies all the counters into this dictionary.
    return {'label': int(label), 'result': result, 'time': f'{time.time() - t0:.2f}', **stats}


# Read the command-line options, run every requested instance and save the results.
def main():
    # Each add_argument defines one option. nargs='+' means one or more values are accepted.
    p = argparse.ArgumentParser()
    p.add_argument('--net', required=True)
    p.add_argument('--img', type=int, nargs='+', required=True)
    p.add_argument('--n', type=int, nargs='+', required=True)
    p.add_argument('--heuristic', choices=['middle', 'sens'], nargs='+', default=['sens'])
    p.add_argument('--node-timeout', type=float, default=10)
    p.add_argument('--timeout', type=float, default=120)
    p.add_argument('--out', required=True)
    p.add_argument('--verbose', action='store_true')
    p.add_argument('--device', default='cpu', choices=['cpu', 'cuda'],
                   help='device of the alpha-beta-CROWN calls (the CROWN checks stay on CPU)')
    p.add_argument('--batch-size', type=int, default=None,
                   help='override solver.batch_size of the network config')
    p.add_argument('--root-timeout', type=float, default=20,
                   help='budget of the first, unsplit alpha-beta-CROWN call')
    p.add_argument('--split-depth', type=int, default=4,
                   help='split with CROWN checks only until this depth, then BaB on each piece')
    args = p.parse_args()
    # Turn --out into a full path, because the current folder was changed at the top of the file.
    args.out = os.path.abspath(os.path.join(os.path.dirname(PATCH_DIR), args.out)
                               if not os.path.isabs(args.out) else args.out)
    # results/split.csv -> results/split_runs
    args.work = os.path.splitext(args.out)[0] + '_runs'

    # Collect the instances already in the CSV, so an interrupted run can be resumed.
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {(r['net'], int(r['img']), int(r['N']), r['method']) for r in csv.DictReader(f)}
    new = not os.path.exists(args.out)
    # 'a' = append: add rows at the end instead of erasing the file.
    with open(args.out, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        # A new file first needs the line with the column names.
        if new:
            w.writeheader()
        for n in args.n:
            row, col = center_position(n)
            for img in args.img:
                for h in args.heuristic:
                    method = f'split-{h}'
                    # Already solved in an earlier run: skip it.
                    if (args.net, img, n, method) in done:
                        continue
                    r = solve(args, args.net, img, n, row, col, h)
                    # Add the instance's settings to the result, then write it as one CSV row.
                    r.update({'net': args.net, 'img': img, 'N': n, 'row': row, 'col': col,
                              'method': method, 'node_timeout': args.node_timeout,
                              'root_timeout': args.root_timeout,
                              'split_depth': args.split_depth, 'timeout': args.timeout})
                    w.writerow(r)
                    # Save to disk now, so nothing is lost if the program is stopped.
                    f.flush()
                    print(f"{args.net} img={img} N={n} {method}: {r['result']} in {r['time']}s "
                          f"nodes={r['nodes']} crown={r['crown_closed']} bab={r['bab_closed']}/{r['bab_calls']} "
                          f"depth={r['max_depth']}", flush=True)


# True only when this file is run directly, not when another file imports it.
if __name__ == '__main__':
    main()
