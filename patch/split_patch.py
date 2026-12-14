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
"""

import argparse
import contextlib
import csv
import io
import os
import pickle
import sys
import time

import torch
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import (ABCROWN_DIR, CONFIG_DIR, PATCH_DIR, center_position,  # noqa: E402
                    use_abcrown_imports)

use_abcrown_imports()
os.chdir(ABCROWN_DIR)
import arguments  # noqa: E402
from abcrown import ABCROWN  # noqa: E402
from patch_data import load_mnist_eran, patch_mask  # noqa: E402
import model_defs  # noqa: E402

FIELDS = ['net', 'img', 'label', 'N', 'row', 'col', 'method', 'result', 'time',
          'nodes', 'crown_closed', 'bab_closed', 'bab_calls', 'max_depth',
          'root_timeout', 'split_depth', 'node_timeout', 'timeout']


def load_model(net):
    with open(os.path.join(CONFIG_DIR, f'{net}.yaml')) as f:
        cfg = yaml.safe_load(f)
    model = getattr(model_defs, cfg['model']['name'])()
    sd = torch.load(os.path.join(ABCROWN_DIR, cfg['model']['path']), map_location='cpu')
    sd = sd.get('state_dict', sd) if isinstance(sd, dict) else sd
    if isinstance(sd, list):
        sd = sd[0]
    model.load_state_dict(sd)
    return model.eval(), cfg


class Bounder:
    """CROWN on a sub-box (unnormalized pixel bounds lo, hi) for the worst margin f_y - f_k.

    bound() returns (worst lower bound, #unstable ReLUs, #ReLUs, A) where A is the linear
    coefficient of the worst margin's lower bound w.r.t. each pixel (in [0, 1] pixel units).
    """

    def __init__(self, model, cfg):
        from auto_LiRPA import BoundedModule, BoundedTensor, PerturbationLpNorm
        self.BoundedTensor, self.Ptb = BoundedTensor, PerturbationLpNorm
        self.mean, self.std = cfg['data']['mean'][0], cfg['data']['std'][0]
        self.lirpa = BoundedModule(model, torch.zeros(1, 1, 28, 28), device='cpu')

    def bound(self, lo, hi, label):
        norm = lambda t: (t - self.mean) / self.std
        C = torch.zeros(1, 9, 10)
        for j, k in enumerate(k for k in range(10) if k != label):
            C[0, j, label], C[0, j, k] = 1.0, -1.0
        x = self.BoundedTensor(norm((lo + hi) / 2), self.Ptb(x_L=norm(lo), x_U=norm(hi)))
        name, out = self.lirpa.input_name[0], self.lirpa.output_name[0]
        lb, _, A = self.lirpa.compute_bounds(x=(x,), C=C, method='CROWN', bound_upper=False,
                                             return_A=True, needed_A_dict={out: [name]})
        unstable = total = 0
        for relu in self.lirpa.relus:
            l, u = relu.inputs[0].lower, relu.inputs[0].upper
            unstable += int(((l < 0) & (u > 0)).sum())
            total += l.numel()
        lA = A[out][name]['lA'][0]
        worst = int(lb[0].argmin())
        return float(lb[0].min()), unstable, total, lA[worst] / self.std


def run_node(cfg_path):
    """One in-process alpha-beta-CROWN call. Returns (status, seconds, domains)."""
    buf = io.StringIO()
    start = time.time()
    with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(buf):
        ABCROWN(args=['--config', cfg_path]).main()
    pkl = arguments.Config['general']['results_file']
    with open(pkl, 'rb') as f:
        out = pickle.load(f)
    status = out['results'][-1][0] if out['results'] else 'unknown'
    domains = sum(r[2] for r in out['bab_ret']) if out['bab_ret'] else 0
    return status, time.time() - start, domains


def split_box(lo, hi, i):
    mid = (lo.flatten()[i] + hi.flatten()[i]) / 2
    hi_l, lo_r = hi.clone().flatten(), lo.clone().flatten()
    hi_l[i], lo_r[i] = mid, mid
    return (lo, hi_l.view_as(hi)), (lo_r.view_as(lo), hi)


def solve(args, net, img, n, row, col, heuristic):
    model, base_cfg = load_model(net)
    X, Y = load_mnist_eran()
    x, label = X[img:img + 1], Y[img]
    mask = patch_mask(n, row, col)
    pix = [int(i) for i in torch.nonzero(mask.flatten()).flatten()]
    # fixed order for 'middle': distance from the patch centre
    cr, cc = row + (n - 1) / 2, col + (n - 1) / 2
    order = sorted(pix, key=lambda i: ((i // 28 - cr) ** 2 + (i % 28 - cc) ** 2, i))
    bounder = Bounder(model, base_cfg)

    work = os.path.join(args.work, f'{net}_img{img}_N{n}_{heuristic}')
    os.makedirs(work, exist_ok=True)
    box_path, pkl = os.path.join(work, 'box.pt'), os.path.join(work, 'out.pkl')
    loader = os.path.join(PATCH_DIR, 'patch_data.py')

    def abcrown(lo, hi, budget, attack):
        torch.save({'x': x, 'lo': lo, 'hi': hi, 'label': label}, box_path)
        cfg = yaml.safe_load(yaml.safe_dump(base_cfg))
        cfg['general'].update({'device': args.device, 'results_file': pkl})
        if args.batch_size:
            cfg['solver']['batch_size'] = args.batch_size
        cfg['data']['dataset'] = f'Customized("{loader}", "patch_box", path="{box_path}")'
        cfg['bab']['timeout'] = float(budget)
        if not attack:
            # the root already ran the full PGD attack on the whole box, a superset of this one
            cfg['attack']['pgd_order'] = 'skip'
        cfg_path = os.path.join(work, 'node.yaml')
        with open(cfg_path, 'w') as f:
            yaml.safe_dump(cfg, f)
        return run_node(cfg_path)

    def choose(lo, hi, A):
        if heuristic == 'sens':
            s = (A.abs() * (hi - lo)[0]).flatten()
            s[~mask.flatten()] = -1
            return int(s.argmax())
        widths = (hi - lo).flatten()
        cands = [p for p in order if widths[p] > 1e-6]
        # round robin: the widest pixel (split the fewest times); ties -> fixed order
        return max(cands, key=lambda p: (widths[p], -order.index(p)))

    t0 = time.time()
    lo0 = torch.where(mask, torch.zeros_like(x), x)
    hi0 = torch.where(mask, torch.ones_like(x), x)
    stats = {'nodes': 0, 'crown_closed': 0, 'bab_closed': 0, 'bab_calls': 0, 'max_depth': 0}
    result = 'verified'

    # 1. root: the full pipeline (with PGD), on a short budget
    status, secs, _ = abcrown(lo0, hi0, min(args.root_timeout, args.timeout), attack=True)
    stats['bab_calls'] += 1
    if args.verbose:
        print(f'  root {status} {secs:.1f}s', flush=True)
    if 'unsafe' in status:
        result = 'falsified'
    elif 'safe' in status:
        stats['bab_closed'] += 1
    else:
        stack = []
        _, _, _, A = bounder.bound(lo0, hi0, int(label))
        a, b = split_box(lo0, hi0, choose(lo0, hi0, A))
        stack = [(b[0], b[1], 1), (a[0], a[1], 1)]  # depth-first
        while stack:
            left = args.timeout - (time.time() - t0)
            if left <= 1:
                result = 'timeout'
                break
            lo, hi, depth = stack.pop()
            stats['nodes'] += 1
            stats['max_depth'] = max(stats['max_depth'], depth)
            lb, unstable, _, A = bounder.bound(lo, hi, int(label))  # 2. cheap CROWN check
            if lb > 0:
                stats['crown_closed'] += 1
                continue
            if depth >= args.split_depth:  # 3. deep enough: full BaB on this piece
                status, secs, doms = abcrown(lo, hi, min(args.node_timeout, left), attack=False)
                stats['bab_calls'] += 1
                if args.verbose:
                    print(f'  node d={depth} lb={lb:.2f} unstable={unstable} {status} '
                          f'{secs:.1f}s domains={doms}', flush=True)
                if 'unsafe' in status:
                    result = 'falsified'
                    break
                if 'safe' in status:
                    stats['bab_closed'] += 1
                    continue
            a, b = split_box(lo, hi, choose(lo, hi, A))
            stack += [(b[0], b[1], depth + 1), (a[0], a[1], depth + 1)]
    return {'label': int(label), 'result': result, 'time': f'{time.time() - t0:.2f}', **stats}


def main():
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
    args.out = os.path.abspath(os.path.join(os.path.dirname(PATCH_DIR), args.out)
                               if not os.path.isabs(args.out) else args.out)
    args.work = os.path.splitext(args.out)[0] + '_runs'

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {(r['net'], int(r['img']), int(r['N']), r['method']) for r in csv.DictReader(f)}
    new = not os.path.exists(args.out)
    with open(args.out, 'a', newline='') as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for n in args.n:
            row, col = center_position(n)
            for img in args.img:
                for h in args.heuristic:
                    method = f'split-{h}'
                    if (args.net, img, n, method) in done:
                        continue
                    r = solve(args, args.net, img, n, row, col, h)
                    r.update({'net': args.net, 'img': img, 'N': n, 'row': row, 'col': col,
                              'method': method, 'node_timeout': args.node_timeout,
                              'root_timeout': args.root_timeout,
                              'split_depth': args.split_depth, 'timeout': args.timeout})
                    w.writerow(r)
                    f.flush()
                    print(f"{args.net} img={img} N={n} {method}: {r['result']} in {r['time']}s "
                          f"nodes={r['nodes']} crown={r['crown_closed']} bab={r['bab_closed']}/{r['bab_calls']} "
                          f"depth={r['max_depth']}", flush=True)


if __name__ == '__main__':
    main()
