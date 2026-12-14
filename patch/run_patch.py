"""Run the alpha-beta-CROWN baseline on patch instances and log a CSV.

    python patch/run_patch.py --nets mnist_6_100 --sizes 1 2 3 \
        --images benchmarks/images.txt --out results/baseline.csv

One abcrown.py process per instance (network, image, N, row, col), so each run
has a clean state and a hard wall-clock limit. Rows already in --out are
skipped, so an interrupted sweep can be resumed by re-running the command.

Position (fixed, one query per image): --position center (default) or --position ROW,COL.
"""

import argparse
import csv
import os
import pickle
import subprocess
import sys
import time

import yaml

from common import (ABCROWN_DIR, BENCH_DIR, CONFIG_DIR, NETS, PATCH_DIR,
                    RESULTS_DIR, center_position, read_indices,
                    use_abcrown_imports)

FIELDS = ['net', 'img', 'label', 'N', 'row', 'col', 'result', 'time',
          'domains', 'raw_status', 'timeout']


def classify(raw, elapsed, timeout):
    """Map abcrown's status string to verified/falsified/timeout/unknown."""
    if raw is None:
        return 'error'
    # abcrown appends " (timed out)" to any status reached after the time limit
    # (utils.py, Logger.summarize_results), e.g. "safe-incomplete (timed out)".
    # Such an answer is over budget, so it counts as a timeout, not a proof.
    if 'timed out' in raw or elapsed >= timeout:
        return 'timeout'
    if 'unsafe' in raw:
        return 'falsified'
    if 'safe' in raw:
        return 'verified'
    return 'unknown'


def deep_update(base, extra):
    for k, v in extra.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            deep_update(base[k], v)
        else:
            base[k] = v
    return base


def run_instance(net, img, n, row, col, args, work_dir):
    tag = f'{net}_img{img}_N{n}_r{row}_c{col}'
    with open(os.path.join(CONFIG_DIR, f'{net}.yaml')) as f:
        cfg = yaml.safe_load(f)
    loader = os.path.join(PATCH_DIR, 'patch_data.py')
    pkl = os.path.join(work_dir, f'{tag}.pkl')
    deep_update(cfg, {
        'general': {'device': args.device, 'results_file': pkl},
        'data': {'dataset': f'Customized("{loader}", "patch_mnist", '
                            f'idx={img}, n={n}, row={row}, col={col})'},
        'bab': {'timeout': args.timeout},
    })
    for override in args.set:
        key, val = override.split('=', 1)
        node = cfg
        *path, last = key.split('.')
        for p in path:
            node = node.setdefault(p, {})
        node[last] = yaml.safe_load(val)

    cfg_path = os.path.join(work_dir, f'{tag}.yaml')
    with open(cfg_path, 'w') as f:
        yaml.safe_dump(cfg, f)
    log_path = os.path.join(work_dir, f'{tag}.log')
    if os.path.exists(pkl):
        os.remove(pkl)

    start = time.time()
    with open(log_path, 'w') as log:
        try:
            subprocess.run([sys.executable, 'abcrown.py', '--config', cfg_path],
                           cwd=ABCROWN_DIR, stdout=log, stderr=subprocess.STDOUT,
                           timeout=args.timeout * 2 + 120, check=False)
        except subprocess.TimeoutExpired:
            pass
    wall = time.time() - start

    raw, elapsed, domains = None, wall, ''
    if os.path.exists(pkl):
        with open(pkl, 'rb') as f:
            out = pickle.load(f)
        if out['results']:
            raw, elapsed = out['results'][-1]
        if out['bab_ret']:
            domains = sum(r[2] for r in out['bab_ret'])
    return raw, elapsed, domains, log_path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--nets', nargs='+', default=NETS)
    p.add_argument('--images', default=os.path.join(BENCH_DIR, 'images.txt'),
                   help='file of image indices into the ERAN MNIST set')
    p.add_argument('--img', type=int, nargs='+', help='image indices (overrides --images)')
    p.add_argument('--sizes', type=int, nargs='+', required=True, help='patch sizes N')
    p.add_argument('--position', default='center', help='"center" or "ROW,COL"')
    p.add_argument('--timeout', type=float, default=900)
    p.add_argument('--device', default='cuda', choices=['cuda', 'cpu'])
    p.add_argument('--set', nargs='*', default=[],
                   help='extra config overrides, e.g. bab.branching.method=sb')
    p.add_argument('--out', default=os.path.join(RESULTS_DIR, 'baseline.csv'))
    args = p.parse_args()

    images = args.img if args.img else read_indices(args.images)
    use_abcrown_imports()
    from patch_data import load_mnist_eran  # needs abcrown on sys.path
    _, labels = load_mnist_eran()

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    work_dir = os.path.splitext(os.path.abspath(args.out))[0] + '_runs'
    os.makedirs(work_dir, exist_ok=True)

    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {(r['net'], int(r['img']), int(r['N']), int(r['row']), int(r['col']))
                    for r in csv.DictReader(f)}
    new_file = not os.path.exists(args.out)
    with open(args.out, 'a', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for net in args.nets:
            for n in args.sizes:
                if args.position == 'center':
                    row, col = center_position(n)
                else:
                    row, col = map(int, args.position.split(','))
                for img in images:
                    key = (net, img, n, row, col)
                    if key in done:
                        continue
                    raw, elapsed, domains, log = run_instance(net, img, n, row, col, args, work_dir)
                    result = classify(raw, elapsed, args.timeout)
                    writer.writerow({
                        'net': net, 'img': img, 'label': int(labels[img]), 'N': n,
                        'row': row, 'col': col, 'result': result,
                        'time': f'{elapsed:.2f}', 'domains': domains,
                        'raw_status': raw, 'timeout': args.timeout,
                    })
                    f.flush()
                    print(f'{net} img={img} N={n} @({row},{col}): {result} '
                          f'in {elapsed:.1f}s domains={domains}'
                          + (f'  [see {log}]' if result == 'error' else ''))


if __name__ == '__main__':
    main()
