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


# PGD attack: start from random patches and change the pixels step by step so that the
# correct digit loses. Returns (was a misclassified image found, smallest margin).
def pgd(model, x, y, mask, mean, std, restarts=50, steps=200, alpha=0.05):
    # The mask as numbers: 1 inside the patch, 0 outside.
    m = mask.float()
    # Copy the image "restarts" times, to attack from many random starting patches at once.
    xs = x.repeat(restarts, 1, 1, 1)
    # adv = the images being attacked: random pixels in the patch, original pixels outside.
    adv = torch.where(mask, torch.rand_like(xs), xs)
    for _ in range(steps):
        # Ask PyTorch to track how the result depends on the pixels.
        adv.requires_grad_(True)
        out = model((adv - mean) / std)
        # Best score among the wrong digits (the correct one is set very low so it is never picked).
        other = out.clone()
        other[:, y] = -1e9
        # Margin = correct score - best wrong score. Negative means misclassified.
        margin = out[:, y] - other.max(1).values
        if (margin < 0).any():
            return True, float(margin.min())
        # Gradient: in which direction each pixel changes the margin. The comma in "g, =" takes
        # the only item out of the returned tuple.
        g, = torch.autograd.grad(margin.sum(), adv)
        # Move each patch pixel by alpha in the direction that lowers the margin, staying in [0, 1].
        adv = (adv.detach() - alpha * g.sign() * m).clamp(0, 1)
        # Make sure the pixels outside the patch are still the original ones.
        adv = torch.where(mask, adv, xs)
    # Check the images once more after the last step.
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
    # Networks already loaded, so each one is loaded only once.
    models = {}
    rows = []
    for path in args.csvs:
        with open(path) as f:
            # DictReader turns each CSV line into a dictionary {column name: value}.
            rows += list(csv.DictReader(f))
    # Fix the random numbers, so every run gives the same result.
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
            # A contradiction: the verifier said "verified", but our attack broke it.
            ok = not (found and r['result'] == 'verified')
            # True counts as 1, so this adds 1 for every contradiction.
            bad += not ok
            w.writerow([net, img, n, r['result'], int(found), f'{marg:.4f}', int(ok)])
    print(f'{len(rows)} rows checked, {bad} contradictions (verified but attacked)')


if __name__ == '__main__':
    main()
