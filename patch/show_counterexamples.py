"""Recreate the counterexamples behind the "falsified" results and draw them before / after.

    python patch/show_counterexamples.py results/baseline_*.csv --per-net 4

For each falsified (network, image, N) row, run the patch-restricted PGD attack of
check_attack.py, keep the adversarial image, and check it: pixels outside the patch are
exactly the original ones, every patch pixel is in [0, 1], and the network's answer differs
from the true label. Writes
  results/counterexamples.csv    one row per falsified instance: label, new prediction, confidences
  results/counterexamples.npz    the original and adversarial images (key "<net>_img<i>_N<n>")
  plots/counterexamples.png      before / after pairs, the smallest falsified N first per network
"""

import argparse
import csv
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import ROOT, use_abcrown_imports  # noqa: E402

use_abcrown_imports()
from patch_data import load_mnist_eran, patch_mask  # noqa: E402
from split_patch import load_model  # noqa: E402


def attack(model, x, y, mask, mean, std, restarts=50, steps=200, alpha=0.05, seed=0):
    """Signed-gradient PGD on the patch pixels only; returns the most misclassified image or None."""
    g = torch.Generator().manual_seed(seed)
    m = mask.float()
    xs = x.repeat(restarts, 1, 1, 1)
    adv = torch.where(mask, torch.rand(xs.shape, generator=g), xs)
    best = None
    for _ in range(steps + 1):
        adv.requires_grad_(True)
        out = model((adv - mean) / std)
        other = out.clone()
        other[:, y] = -1e9
        margin = out[:, y] - other.max(1).values
        if (margin < 0).any():
            i = int(margin.argmin())
            best = adv[i:i + 1].detach().clone()
            break
        grad, = torch.autograd.grad(margin.sum(), adv)
        adv = (adv.detach() - alpha * grad.sign() * m).clamp(0, 1)
        adv = torch.where(mask, adv, xs)
    return best


def predict(model, img, mean, std):
    with torch.no_grad():
        p = torch.softmax(model((img - mean) / std), 1)[0]
    return int(p.argmax()), p


def main():
    p = argparse.ArgumentParser()
    p.add_argument('csvs', nargs='+')
    p.add_argument('--per-net', type=int, default=4, help='examples per network in the figure')
    p.add_argument('--out-csv', default=os.path.join(ROOT, 'results', 'counterexamples.csv'))
    p.add_argument('--out-npz', default=os.path.join(ROOT, 'results', 'counterexamples.npz'))
    p.add_argument('--out-png', default=os.path.join(ROOT, 'plots', 'counterexamples.png'))
    args = p.parse_args()

    X, Y = load_mnist_eran()
    rows = []
    for path in args.csvs:
        rows += [r for r in csv.DictReader(open(path)) if r['result'] == 'falsified']
    rows.sort(key=lambda r: (r['net'], int(r['N']), int(r['img'])))

    models, found, arrays = {}, [], {}
    with open(args.out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['net', 'img', 'N', 'row', 'col', 'label', 'pred_before', 'conf_before',
                    'pred_after', 'conf_after', 'conf_label_after', 'reproduced'])
        for r in rows:
            net, img, n, row, col = r['net'], int(r['img']), int(r['N']), int(r['row']), int(r['col'])
            if net not in models:
                model, cfg = load_model(net)
                models[net] = (model, cfg['data']['mean'][0], cfg['data']['std'][0])
            model, mean, std = models[net]
            x, y = X[img:img + 1], int(Y[img])
            mask = patch_mask(n, row, col)
            pb, probs_b = predict(model, x, mean, std)
            adv = attack(model, x, y, mask, mean, std)
            if adv is None:
                w.writerow([net, img, n, row, col, y, pb, f'{probs_b[pb]:.3f}', '', '', '', 0])
                continue
            # The counterexample must be a valid patch image and really change the answer.
            assert torch.equal(adv[~mask.expand_as(adv)], x[~mask.expand_as(x)])
            assert adv.min() >= 0 and adv.max() <= 1
            pa, probs_a = predict(model, adv, mean, std)
            assert pa != y
            w.writerow([net, img, n, row, col, y, pb, f'{probs_b[pb]:.3f}', pa,
                        f'{probs_a[pa]:.3f}', f'{probs_a[y]:.3f}', 1])
            key = f'{net}_img{img}_N{n}'
            arrays[key + '_before'] = x[0, 0].numpy()
            arrays[key + '_after'] = adv[0, 0].numpy()
            found.append(dict(net=net, img=img, n=n, row=row, col=col, y=y, pb=pb, cb=float(probs_b[pb]),
                              pa=pa, ca=float(probs_a[pa]), x=x[0, 0].numpy(), adv=adv[0, 0].numpy()))
    np.savez_compressed(args.out_npz, **arrays)
    print(f'{len(found)} of {len(rows)} falsified instances reproduced')
    draw(found, args.per_net, args.out_png)


def draw(found, per_net, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    nets = sorted({e['net'] for e in found})
    picks = []
    for net in nets:
        # smallest patch first; one example per image
        seen, chosen = set(), []
        for e in sorted((e for e in found if e['net'] == net), key=lambda e: (e['n'], e['img'])):
            if e['img'] not in seen:
                seen.add(e['img'])
                chosen.append(e)
            if len(chosen) == per_net:
                break
        picks.append((net, chosen))

    cols = per_net
    fig, axes = plt.subplots(2 * len(picks), cols, figsize=(2.1 * cols, 4.6 * len(picks)))
    axes = np.atleast_2d(axes)
    for k, (net, chosen) in enumerate(picks):
        for j in range(cols):
            top, bot = axes[2 * k, j], axes[2 * k + 1, j]
            for ax in (top, bot):
                ax.set_xticks([])
                ax.set_yticks([])
            if j >= len(chosen):
                top.axis('off')
                bot.axis('off')
                continue
            e = chosen[j]
            for ax, im in ((top, e['x']), (bot, e['adv'])):
                ax.imshow(im, cmap='gray', vmin=0, vmax=1)
                ax.add_patch(Rectangle((e['col'] - 0.5, e['row'] - 0.5), e['n'], e['n'],
                                       fill=False, edgecolor='#e8453c', linewidth=1.6))
            top.set_title(f"image {e['img']}, {e['n']}×{e['n']} patch\n"
                          f"before: {e['pb']} ({e['cb']:.0%})", fontsize=9)
            bot.set_title(f"after: {e['pa']} ({e['ca']:.0%})", fontsize=9, color='#c5221f')
        axes[2 * k, 0].set_ylabel(f'{net}\nbefore', fontsize=9)
        axes[2 * k + 1, 0].set_ylabel('after', fontsize=9)
    fig.suptitle('Counterexamples: only the pixels inside the red square changed', fontsize=11)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=150)
    print(f'wrote {path}')


if __name__ == '__main__':
    main()
