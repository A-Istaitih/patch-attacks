"""Pick the benchmark images: K per class, correctly classified by every network.

    python patch/select_images.py --per-class 2 --out benchmarks/images.txt

Scans the 1000 ERAN MNIST images in order and keeps the first K per class that
all networks in --nets classify correctly. The output is fixed once committed.
"""

import argparse
import os

import torch
import yaml

from common import ABCROWN_DIR, BENCH_DIR, CONFIG_DIR, NETS, use_abcrown_imports

# Must run before the next imports, because they live in alpha-beta-CROWN's folder.
use_abcrown_imports()
import model_defs  # noqa: E402
from patch_data import load_mnist_eran  # noqa: E402


# Build a network with its trained weights. Returns (network, mean, std).
def load_net(name):
    with open(os.path.join(CONFIG_DIR, f'{name}.yaml')) as f:
        cfg = yaml.safe_load(f)
    # getattr looks up the function with this name in model_defs; the last () calls it.
    model = getattr(model_defs, cfg['model']['name'])()
    # sd = the trained weights. Some files wrap them in a dict or a list, so unwrap.
    sd = torch.load(os.path.join(ABCROWN_DIR, cfg['model']['path']), map_location='cpu')
    if 'state_dict' in sd:
        sd = sd['state_dict']
    if isinstance(sd, list):
        sd = sd[0]
    model.load_state_dict(sd)
    # Switch the network from training mode to prediction mode.
    model.eval()
    return model, cfg['data']['mean'][0], cfg['data']['std'][0]


def main():
    # Command-line options.
    p = argparse.ArgumentParser()
    p.add_argument('--nets', nargs='+', default=NETS)
    p.add_argument('--per-class', type=int, default=2)
    p.add_argument('--out', default=os.path.join(BENCH_DIR, 'images.txt'))
    args = p.parse_args()

    X, y = load_mnist_eran()
    # One True/False per image; it stays True only while every network gets the image right.
    correct = torch.ones(len(y), dtype=torch.bool)
    for name in args.nets:
        model, mean, std = load_net(name)
        # We only predict here, so PyTorch does not need to track gradients.
        with torch.no_grad():
            # The network gives 10 scores per image; argmax(1) picks the digit with the highest score.
            pred = model((X - mean) / std).argmax(1)
        # True counts as 1 and False as 0, so the mean is the share of correct answers.
        acc = (pred == y).float().mean().item()
        print(f'{name}: clean accuracy {acc:.3f} on {len(y)} ERAN images')
        # &= means "and": keep True only if this network is right as well.
        correct &= pred == y

    chosen = []
    # For each digit 0-9, take the first images that all networks classify correctly.
    for c in range(10):
        idx = torch.nonzero(correct & (y == c)).flatten()[:args.per_class].tolist()
        if len(idx) < args.per_class:
            raise RuntimeError(f'Only {len(idx)} usable images for class {c}')
        chosen += idx
    chosen.sort()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    # Write one image number per line.
    with open(args.out, 'w') as f:
        f.write('\n'.join(map(str, chosen)) + '\n')
    print(f'Wrote {len(chosen)} indices to {args.out}: {chosen}')


if __name__ == '__main__':
    main()
