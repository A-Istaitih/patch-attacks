"""Phase 4: how loose is CROWN as the patch grows, and how many ReLUs are unstable.

    python patch/analyze_bounds.py --out results/bounds_growth.csv

For every network, frozen image and patch shape in the growth sequence
1x1, 1x2, 2x2, 2x3, 3x3, ... (centered), compute with auto_LiRPA:
  * crown_lb:  CROWN lower bound of the worst margin  min_k f_y - f_k  (>0 = verified by CROWN)
  * unstable:  ReLUs whose pre-activation bounds straddle 0 (from the same CROWN pass)
  * pixels:    perturbed pixels (h*w)
Also, for the hard 4x4 patch, the same two numbers after splitting the patch with the
sensitivity heuristic to depth d (mean over the 2^d leaves), to see whether input splitting
shrinks the problem.
"""

import argparse
import csv
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BENCH_DIR, NETS, read_indices, use_abcrown_imports  # noqa: E402

use_abcrown_imports()
from patch_data import load_mnist_eran  # noqa: E402
from split_patch import Bounder, load_model  # noqa: E402


# The growing list of patch shapes: (1,1), (1,2), (2,2), (2,3), ... up to (max_n, max_n).
def shapes(max_n):
    out = []
    for n in range(1, max_n + 1):
        out.append((n, n))
        if n < max_n:
            out.append((n, n + 1))
    return out


def main():
    # Command-line options.
    p = argparse.ArgumentParser()
    p.add_argument('--nets', nargs='+', default=NETS)
    p.add_argument('--max-n', type=int, default=7)
    p.add_argument('--split-n', type=int, default=4)
    p.add_argument('--split-depth', type=int, default=8)
    p.add_argument('--out', default='results/bounds_growth.csv')
    p.add_argument('--out-split', default='results/bounds_split.csv')
    args = p.parse_args()
    imgs = read_indices(os.path.join(BENCH_DIR, 'images.txt'))
    X, Y = load_mnist_eran()

    # Open both output files: w writes to the first one, ws to the second one.
    with open(args.out, 'w', newline='') as f, open(args.out_split, 'w', newline='') as g:
        w = csv.writer(f)
        w.writerow(['net', 'img', 'h', 'w', 'pixels', 'crown_lb', 'unstable', 'relus'])
        ws = csv.writer(g)
        ws.writerow(['net', 'img', 'N', 'depth', 'leaves', 'mean_lb', 'max_lb', 'min_lb',
                     'mean_unstable', 'leaves_verified'])
        for net in args.nets:
            # The * passes the two values returned by load_model as two separate arguments.
            b = Bounder(*load_model(net))
            for img in imgs:
                x, y = X[img:img + 1], int(Y[img])
                # Part 1: bounds for each patch shape.
                for h, wd in shapes(args.max_n):
                    # Top-left corner of the centered patch.
                    r, c = (28 - h) // 2, (28 - wd) // 2
                    # Mask: True inside the patch.
                    m = torch.zeros_like(x, dtype=torch.bool)
                    m[..., r:r + h, c:c + wd] = True
                    # Patch pixels may go from 0 to 1; all others stay fixed.
                    lo, hi = torch.where(m, 0.0, x), torch.where(m, 1.0, x)
                    # Lower bound, unstable ReLUs, total ReLUs; the coefficients are ignored here.
                    lb, un, tot, _ = b.bound(lo, hi, y)
                    w.writerow([net, img, h, wd, h * wd, f'{lb:.4f}', un, tot])
                # split the N x N patch by sensitivity, breadth-first, to depth D
                n = args.split_n
                r = (28 - n) // 2
                m = torch.zeros_like(x, dtype=torch.bool)
                m[..., r:r + n, r:r + n] = True
                # Part 2. Start with a single box (the whole patch) and split all open boxes at each depth.
                leaves = [(torch.where(m, 0.0, x), torch.where(m, 1.0, x))]
                for d in range(args.split_depth + 1):
                    # Compute the bounds of every box; each result is (lower bound, unstable, total, A).
                    res = [b.bound(lo, hi, y) for lo, hi in leaves]
                    lbs = torch.tensor([q[0] for q in res])
                    uns = torch.tensor([float(q[1]) for q in res])
                    # Save the summary of this depth.
                    ws.writerow([net, img, n, d, len(leaves), f'{lbs.mean():.4f}',
                                 f'{lbs.max():.4f}', f'{lbs.min():.4f}', f'{uns.mean():.1f}',
                                 int((lbs > 0).sum())])
                    if d == args.split_depth:
                        break
                    # Build the boxes of the next depth.
                    nxt = []
                    for (lo, hi), q in zip(leaves, res):
                        if q[0] > 0:
                            continue  # verified leaf: not split further
                        # Pick the pixel with the largest influence times range width, inside the patch only.
                        s = (q[3].abs() * (hi - lo)[0]).flatten()
                        s[~m.flatten()] = -1
                        i = int(s.argmax())
                        # Cut that pixel's range in the middle, which gives two new boxes.
                        mid = (lo.flatten()[i] + hi.flatten()[i]) / 2
                        h1, l2 = hi.clone().flatten(), lo.clone().flatten()
                        h1[i], l2[i] = mid, mid
                        nxt += [(lo, h1.view_as(hi)), (l2.view_as(lo), hi)]
                    leaves = nxt
                    # Every box is verified, so nothing is left to split.
                    if not leaves:
                        break
                f.flush(); g.flush()
                print(net, img, 'done', flush=True)


if __name__ == '__main__':
    main()
