"""Summarize the hard-set comparison: verified count and times per method and network."""
import csv, glob, os, statistics as st
# The results folder of the project.
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
# Read all CSV files matching a name pattern (* = anything) into a dictionary:
# (network, image, method) -> (result, time).
def load(pat, method=None):
    out = {}
    for p in sorted(glob.glob(os.path.join(R, pat))):
        for r in csv.DictReader(open(p)):
            # "method or r['method']" uses the given name, or the CSV's own column if none was given.
            out[(r['net'], int(r['img']), method or r['method'])] = (r['result'], float(r['time']))
    return out
# Gather the results of all methods in one dictionary.
rows = {}
rows.update(load('hard_baseline_*.csv', 'baseline'))
rows.update(load('hard_inputsplit_*.csv', 'input-split'))
rows.update(load('hard_split_*.csv'))
nets = ['mnist_6_100', 'mnist_9_200', 'mnist_conv_small']
methods = ['baseline', 'input-split', 'split-middle', 'split-sens']
for net in nets:
    # All the images tested for this network, without duplicates (a set keeps each value once).
    imgs = sorted({k[1] for k in rows if k[0] == net})
    print(f'{net}: {len(imgs)} instances')
    for m in methods:
        # .get() returns None instead of an error when a result is missing.
        res = [rows.get((net, i, m)) for i in imgs]
        # Times of the verified instances only.
        v = [t for r in res if r and r[0] == 'verified' for t in [r[1]]]
        # Number of images with no result for this method.
        miss = sum(r is None for r in res)
        # :13s and :6.1f set the column width and decimals; st.median is the middle value.
        print(f'  {m:13s} verified {len(v):2d}/{len(imgs)}  median t {st.median(v) if v else 0:6.1f}s  total-time-verified {sum(v):6.1f}  missing {miss}')
    # For each image, the first letter of each method's result: v(erified), f(alsified),
    # t(imeout) or ? (missing), in the order of "methods".
    print('  per image:', ' '.join(f"{i}:" + ''.join((rows.get((net, i, m), ('?',))[0][0]) for m in methods) for i in imgs))
