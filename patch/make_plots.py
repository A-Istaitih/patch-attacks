"""Phase 6 plots from the CSVs in results/.

    python patch/make_plots.py

Writes to plots/:
  outcomes.png      verified / falsified / timeout per patch size N, per network (baseline)
  bound_growth.png  CROWN worst-margin lower bound and unstable ReLUs vs perturbed pixels
  split_depth.png   the same two numbers vs input-split depth, for the 4x4 patch
  cactus.png        instances verified within t seconds, per method (hard set)
  scatter.png       baseline time vs split time, per instance (hard set)
"""

import csv
import glob
import os
import statistics as st
from collections import defaultdict

import matplotlib

# Draw straight to image files, without opening a window.
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES, OUT = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'plots')
NETS = ['mnist_6_100', 'mnist_9_200', 'mnist_conv_small']
# Colors as hex codes, then default styling for all the plots.
GREY, BLUE = '#9aa0a6', '#1a73e8'
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})


# Read all rows from every CSV in results/ whose name matches the pattern (* = anything).
def rows(pattern):
    out = []
    for p in sorted(glob.glob(os.path.join(RES, pattern))):
        with open(p) as f:
            out += list(csv.DictReader(f))
    return out


# Stacked bars: how many images were verified / falsified / timeout for each patch size.
def outcomes():
    # One figure with 3 plots side by side, one per network.
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    colors = {'verified': BLUE, 'falsified': '#d93025', 'timeout': GREY}
    for ax, net in zip(axes, NETS):
        rs = [r for r in rows(f'baseline_{net}.csv')]
        # The patch sizes found in the data, sorted and without duplicates.
        ns = sorted({int(r['N']) for r in rs})
        # Height at which the next bar segment starts, so the segments are stacked.
        bottom = [0] * len(ns)
        for res in ['verified', 'falsified', 'timeout']:
            # Count the images with this result, for each patch size.
            vals = [sum(1 for r in rs if int(r['N']) == n and r['result'] == res) for n in ns]
            ax.bar(ns, vals, bottom=bottom, color=colors[res], label=res, width=0.7)
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax.set_title(net)
        ax.set_xlabel('patch size N (N x N, centered)')
        ax.set_xticks(ns)
    axes[0].set_ylabel('images (of 20)')
    axes[-1].legend(frameon=False, loc='upper right')
    fig.suptitle('Baseline alpha-beta-CROWN, 120 s per instance', x=0.01, ha='left')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'outcomes.png'), dpi=160)


# Lines: how the bound and the share of unstable ReLUs change as the patch grows.
def bound_growth():
    rs = rows('bounds_growth.csv')
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    for net, c in zip(NETS, [BLUE, '#5f6368', '#80868b']):
        # defaultdict(list) creates an empty list automatically for every new key.
        # by: pixels -> list of bounds. un: pixels -> list of unstable shares.
        by = defaultdict(list)
        un = defaultdict(list)
        for r in rs:
            if r['net'] == net:
                by[int(r['pixels'])].append(float(r['crown_lb']))
                un[int(r['pixels'])].append(int(r['unstable']) / int(r['relus']))
        # Plot the median over the images for each number of pixels.
        px = sorted(by)
        a1.plot(px, [st.median(by[p]) for p in px], marker='o', ms=3, color=c, label=net)
        a2.plot(px, [100 * st.median(un[p]) for p in px], marker='o', ms=3, color=c, label=net)
    # Line at 0: above it, CROWN alone verifies the image.
    a1.axhline(0, color='black', lw=0.8)
    # symlog = logarithmic scale that also works for negative numbers.
    a1.set_yscale('symlog', linthresh=1)
    a1.set_xlabel('perturbed pixels (1x1, 1x2, 2x2, ... 7x7)')
    a1.set_ylabel('CROWN lower bound of worst margin\n(median of 20 images; > 0 = verified)')
    a2.set_xlabel('perturbed pixels')
    a2.set_ylabel('unstable ReLUs (% of all, median)')
    a1.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'bound_growth.png'), dpi=160)


# Lines: how much splitting the patch improves the bound.
def split_depth():
    rs = rows('bounds_split.csv')
    # Total number of ReLUs in each network.
    relus = {r['net']: int(r['relus']) for r in rows('bounds_growth.csv')}
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.6))
    for net, c in zip(NETS, [BLUE, '#5f6368', '#80868b']):
        # Bound before any split, only for the images that CROWN did not verify at once.
        root = {r['img']: float(r['min_lb']) for r in rs
                if r['net'] == net and r['depth'] == '0' and float(r['min_lb']) <= 0}
        gap, un = defaultdict(list), defaultdict(list)
        for r in rs:
            if r['net'] == net and r['img'] in root:
                # worst open leaf's bound as a share of the root's (1 = no progress, 0 = closed)
                gap[int(r['depth'])].append(min(float(r['min_lb']), 0) / root[r['img']])
                un[int(r['depth'])].append(100 * float(r['mean_unstable']) / relus[net])
        ds = sorted(gap)
        a1.plot(ds, [100 * st.median(gap[d]) for d in ds], marker='o', ms=3, color=c,
                label=f'{net} ({len(root)} images)')
        a2.plot(ds, [st.median(un[d]) for d in ds], marker='o', ms=3, color=c, label=net)
    a1.set_ylim(0, 105)
    a1.set_xlabel('split depth d (up to 2^d sub-boxes, sensitivity heuristic)')
    a1.set_ylabel('worst leaf bound, % of root bound\n(median over images; 0 = all closed)')
    a2.set_xlabel('split depth d')
    a2.set_ylabel('unstable ReLUs per open leaf\n(% of all ReLUs, median)')
    a1.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'split_depth.png'), dpi=160)


def method_rows():
    """{method: {(net, img, N): (result, time)}} for the hard-set comparison."""
    # A dictionary of dictionaries: first the method, then the instance.
    m = defaultdict(dict)
    for r in rows('hard_baseline_*.csv'):
        m['baseline (ReLU BaB)'][(r['net'], r['img'], r['N'])] = (r['result'], float(r['time']))
    for r in rows('hard_inputsplit_*.csv'):
        m['input split (sb)'][(r['net'], r['img'], r['N'])] = (r['result'], float(r['time']))
    for r in rows('hard_split_*.csv'):
        m[r['method']][(r['net'], r['img'], r['N'])] = (r['result'], float(r['time']))
    return m


# Cactus plot: how many instances each method verifies within t seconds (higher is better).
def cactus():
    m = method_rows()
    # No hard-set results yet: nothing to draw.
    if not m:
        return
    fig, ax = plt.subplots(figsize=(6.5, 4))
    # Color and line style of each method.
    styles = {'baseline (ReLU BaB)': ('black', '-'), 'input split (sb)': (GREY, '--'),
              'split-middle': ('#5f6368', ':'), 'split-sens': (BLUE, '-')}
    for name, d in m.items():
        # Sorted times of the verified instances; the line goes up by 1 at each of them.
        ts = sorted(t for res, t in d.values() if res == 'verified')
        c, ls = styles.get(name, (GREY, '-'))
        ax.step([0] + ts, list(range(len(ts) + 1)), where='post', color=c, ls=ls,
                label=f'{name}: {len(ts)}/{len(d)}')
    ax.set_xlabel('time limit t (s)')
    ax.set_ylabel('hard instances verified within t')
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'cactus.png'), dpi=160)


# One dot per instance: baseline time (x) against our split time (y).
# Dots below the diagonal are instances where our method was faster.
def scatter():
    m = method_rows()
    base, ours = m.get('baseline (ReLU BaB)'), m.get('split-sens')
    if not base or not ours:
        return
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    # & keeps only the instances that both methods ran.
    keys = sorted(set(base) & set(ours))
    tmax = max(float(r['timeout']) for r in rows('hard_baseline_*.csv'))
    # Unsolved instances have no real time, so draw them a little beyond the time limit.
    cap = lambda res, t: t if res in ('verified', 'falsified') else tmax * 1.1
    xs = [cap(*base[k]) for k in keys]
    ys = [cap(*ours[k]) for k in keys]
    ax.scatter(xs, ys, s=18, color=BLUE)
    # The diagonal, where both methods take equally long.
    ax.plot([0.05, tmax * 1.2], [0.05, tmax * 1.2], color=GREY, lw=0.8)
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel('baseline time (s, timeout drawn at 1.1 x limit)')
    ax.set_ylabel('split-sens time (s)')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'scatter.png'), dpi=160)


# True only when this file is run directly, not when another file imports it.
if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    # Functions can be stored in a tuple and called one after the other.
    for f in (outcomes, bound_growth, split_depth, cactus, scatter):
        f()
        print('done', f.__name__)
