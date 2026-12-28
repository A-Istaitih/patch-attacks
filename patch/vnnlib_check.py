"""Cross-check the patch loader against an equivalent VNNLIB specification (Phase 2).

For a sample of instances that the baseline decided quickly, write the same patch query
as a VNNLIB file (784 input bounds, "some other class scores >= the label" as the unsafe
region) and run alpha-beta-CROWN on it through its own VNNLIB parser instead of
patch_data.py. Both routes must give the same answer.

    python patch/vnnlib_check.py results/baseline_*.csv --per-outcome 3 --out results/vnnlib_check.csv
"""

import argparse
import csv
import os
import pickle
import subprocess
import sys
import time

import yaml

from common import ABCROWN_DIR, CONFIG_DIR, use_abcrown_imports

use_abcrown_imports()
from patch_data import load_mnist_eran, patch_bounds  # noqa: E402
from run_patch import classify  # noqa: E402


# Write the question as a VNNLIB file, a standard text format for verification problems.
# X_0..X_783 are the pixels and Y_0..Y_9 are the scores of the digits.
def write_vnnlib(path, lo, hi, label):
    lo, hi = lo.flatten().tolist(), hi.flatten().tolist()
    with open(path, 'w') as f:
        # Declare the input and output variables.
        for i in range(len(lo)):
            f.write(f'(declare-const X_{i} Real)\n')
        for k in range(10):
            f.write(f'(declare-const Y_{k} Real)\n')
        # Limits of each pixel. zip pairs up lo and hi, enumerate adds the counter i,
        # and !r prints the number with full precision.
        for i, (l, u) in enumerate(zip(lo, hi)):
            f.write(f'(assert (>= X_{i} {l!r}))\n(assert (<= X_{i} {u!r}))\n')
        # Unsafe region: some other class scores at least as high as the label.
        f.write('(assert (or\n')
        for k in range(10):
            if k != label:
                f.write(f'  (and (>= Y_{k} Y_{label}))\n')
        f.write('))\n')


# Verify one instance through a VNNLIB file. Returns (result, seconds).
def run(net, img, n, row, col, timeout, work):
    with open(os.path.join(CONFIG_DIR, f'{net}.yaml')) as f:
        cfg = yaml.safe_load(f)
    X, Y = load_mnist_eran()
    x, label = X[img:img + 1], int(Y[img])
    mean, std = cfg['data']['mean'][0], cfg['data']['std'][0]
    _, lo, hi = patch_bounds(x, n, row, col, mean, std)  # model-input (normalized) space

    # A unique name for this instance, used for its files.
    tag = f'{net}_img{img}_N{n}_r{row}_c{col}'
    spec = os.path.join(work, f'{tag}.vnnlib')
    write_vnnlib(spec, lo, hi, label)
    out_pkl = os.path.join(work, f'{tag}.pkl')
    cfg.pop('data', None)  # no dataset: the input box comes from the VNNLIB file
    cfg['model']['input_shape'] = [-1, 1, 28, 28]
    cfg['specification'] = {'vnnlib_path': spec}
    cfg['general'].update({'device': 'cpu', 'results_file': out_pkl})
    cfg['bab']['timeout'] = timeout
    cfg_path = os.path.join(work, f'{tag}.yaml')
    with open(cfg_path, 'w') as f:
        yaml.safe_dump(cfg, f)
    # Delete an old answer, so it cannot be mistaken for the new one.
    if os.path.exists(out_pkl):
        os.remove(out_pkl)
    # Run abcrown.py as a separate program and save what it prints in a log file.
    t0 = time.time()
    with open(os.path.join(work, f'{tag}.log'), 'w') as log:
        subprocess.run([sys.executable, 'abcrown.py', '--config', cfg_path], cwd=ABCROWN_DIR,
                       stdout=log, stderr=subprocess.STDOUT, timeout=timeout * 2 + 120, check=False)
    # Read the answer, if there is one.
    raw, elapsed = None, time.time() - t0
    if os.path.exists(out_pkl):
        with open(out_pkl, 'rb') as f:
            out = pickle.load(f)
        if out['results']:
            raw, elapsed = out['results'][-1]
    # PyTorch model + VNNLIB runs in "customized_data" mode, which writes the same
    # pickle as run_patch.py; read it the same way.
    return classify(raw, elapsed, timeout), elapsed


def main():
    # Command-line options.
    p = argparse.ArgumentParser()
    p.add_argument('csvs', nargs='+', help='baseline CSVs from run_patch.py')
    p.add_argument('--per-outcome', type=int, default=3,
                   help='instances per (network, verified/falsified)')
    p.add_argument('--max-time', type=float, default=15, help='only instances decided this fast')
    p.add_argument('--timeout', type=float, default=120)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    work = os.path.splitext(os.path.abspath(args.out))[0] + '_runs'
    os.makedirs(work, exist_ok=True)

    # Choose the sample: instances that were decided quickly, with patch size 2 or more.
    picked = []
    for path in args.csvs:
        rows = [r for r in csv.DictReader(open(path))
                if r['result'] in ('verified', 'falsified') and float(r['time']) < args.max_time
                and int(r['N']) >= 2]
        for outcome in ('verified', 'falsified'):
            cand = [r for r in rows if r['result'] == outcome]
            # spread the sample over patch sizes: largest N first
            # The minus sign sorts N from large to small.
            cand.sort(key=lambda r: (-int(r['N']), int(r['img'])))
            # [:k] takes the first k items.
            picked += cand[:args.per_outcome]

    # Run each chosen instance again through VNNLIB and compare with the earlier result.
    agree = 0
    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['net', 'img', 'N', 'row', 'col', 'loader_result', 'vnnlib_result', 'vnnlib_time', 'agree'])
        for r in picked:
            res, secs = run(r['net'], int(r['img']), int(r['N']), int(r['row']), int(r['col']),
                            args.timeout, work)
            ok = res == r['result']
            agree += ok
            w.writerow([r['net'], r['img'], r['N'], r['row'], r['col'], r['result'], res, f'{secs:.1f}', ok])
            f.flush()
            print(f"{r['net']} img={r['img']} N={r['N']}: loader={r['result']} vnnlib={res} "
                  f"({secs:.1f}s) {'OK' if ok else 'MISMATCH'}", flush=True)
    print(f'{agree}/{len(picked)} agree')


if __name__ == '__main__':
    main()
