"""Summarize the hard-set comparison: verified count and times per method and network."""
import csv, glob, os, statistics as st
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
def load(pat, method=None):
    out = {}
    for p in sorted(glob.glob(os.path.join(R, pat))):
        for r in csv.DictReader(open(p)):
            out[(r['net'], int(r['img']), method or r['method'])] = (r['result'], float(r['time']))
    return out
rows = {}
rows.update(load('hard_baseline_*.csv', 'baseline'))
rows.update(load('hard_inputsplit_*.csv', 'input-split'))
rows.update(load('hard_split_*.csv'))
nets = ['mnist_6_100', 'mnist_9_200', 'mnist_conv_small']
methods = ['baseline', 'input-split', 'split-middle', 'split-sens']
for net in nets:
    imgs = sorted({k[1] for k in rows if k[0] == net})
    print(f'{net}: {len(imgs)} instances')
    for m in methods:
        res = [rows.get((net, i, m)) for i in imgs]
        v = [t for r in res if r and r[0] == 'verified' for t in [r[1]]]
        miss = sum(r is None for r in res)
        print(f'  {m:13s} verified {len(v):2d}/{len(imgs)}  median t {st.median(v) if v else 0:6.1f}s  total-time-verified {sum(v):6.1f}  missing {miss}')
    print('  per image:', ' '.join(f"{i}:" + ''.join((rows.get((net, i, m), ('?',))[0][0]) for m in methods) for i in imgs))
