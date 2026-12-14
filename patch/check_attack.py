"""Phase 2 sanity check: an independent patch-restricted PGD attack against the verifier's answers.

    python patch/check_attack.py results/baseline_*.csv --out results/attack_check.csv

For every (net, img, N) row, run our own PGD (signed gradient on the patch pixels only,
random restarts, margin loss over all wrong classes). If it finds an image that is
misclassified, the row must not say "verified" (that would be a soundness bug).
Rows marked "falsified" are confirmed when our attack also finds a counterexample.
"""

import argparse
import csv
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import use_abcrown_imports  # noqa: E402

use_abcrown_imports()
from patch_data import load_mnist_eran, patch_mask  # noqa: E402
from split_patch import load_model  # noqa: E402


def pgd(model, x, y, mask, mean, std, restarts=50, steps=200, alpha=0.05):
    m = mask.float()
    xs = x.repeat(restarts, 1, 1, 1)
    adv = torch.where(mask, torch.rand_like(xs), xs)
    for _ in range(steps):
        adv.requires_grad_(True)
        out = model((adv - mean) / std)
        other = out.clone()
        other[:, y] = -1e9
        margin = out[:, y] - other.max(1).values
        if (margin < 0).any():
            return True, float(margin.min())
        g, = torch.autograd.grad(margin.sum(), adv)
        adv = (adv.detach() - alpha * g.sign() * m).clamp(0, 1)
        adv = torch.where(mask, adv, xs)
    with torch.no_grad():
        out = model((adv - mean) / std)
        other = out.clone()
        other[:, y] = -1e9
        margin = out[:, y] - other.max(1).values
    return bool((margin < 0).any()), float(margin.min())


def main():
    p = argparse.ArgumentParser()
    p.add_argument('csvs', nargs='+')
    p.add_argument('--out', required=True)
    args = p.parse_args()
    X, Y = load_mnist_eran()
    models = {}
    rows = []
    for path in args.csvs:
        with open(path) as f:
            rows += list(csv.DictReader(f))
    torch.manual_seed(0)
    bad = 0
    with open(args.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['net', 'img', 'N', 'verifier', 'pgd_found', 'pgd_min_margin', 'consistent'])
        for r in rows:
            net, img, n = r['net'], int(r['img']), int(r['N'])
            if net not in models:
                model, cfg = load_model(net)
                models[net] = (model, cfg['data']['mean'][0], cfg['data']['std'][0])
            model, mean, std = models[net]
            mask = patch_mask(n, int(r['row']), int(r['col']))
            found, marg = pgd(model, X[img:img + 1], int(Y[img]), mask, mean, std)
            ok = not (found and r['result'] == 'verified')
            bad += not ok
            w.writerow([net, img, n, r['result'], int(found), f'{marg:.4f}', int(ok)])
    print(f'{len(rows)} rows checked, {bad} contradictions (verified but attacked)')


if __name__ == '__main__':
    main()
