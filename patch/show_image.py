"""Print an image's label and save a PNG of it with the patch outlined in red.

    python patch/show_image.py 12            # label + image, no patch
    python patch/show_image.py 12 --n 3      # 3x3 patch, centered
    python patch/show_image.py 12 --n 3 --position 5,8
    python patch/show_image.py --images benchmarks/images.txt --n 3   # all benchmark images

PNGs go to plots/images/.
"""

import argparse
import os

import numpy as np
from PIL import Image

from common import ABCROWN_DIR, ROOT, center_position, read_indices

# Folder with the MNIST images.
DATA = os.path.join(ABCROWN_DIR, 'datasets', 'eran', 'mnist_eran')
SCALE = 12  # 28 px -> 336 px


# Turn one image into an enlarged picture, with a red outline around the patch (if n > 0).
def render(img, n, row, col):
    # Pixels are stored as 0-1, but picture files use whole numbers from 0 to 255.
    gray = (img * 255).astype(np.uint8)
    # Copy the gray values into red, green and blue, then repeat every pixel to enlarge it.
    rgb = np.stack([gray] * 3, -1).repeat(SCALE, 0).repeat(SCALE, 1)
    if n > 0:
        # Corners of the patch in the enlarged picture.
        r0, c0, r1, c1 = row * SCALE, col * SCALE, (row + n) * SCALE - 1, (col + n) * SCALE - 1
        red = np.array([255, 0, 0], dtype=np.uint8)
        # Draw the border 2 pixels thick: top and bottom edges, then left and right edges.
        for t in range(2):
            rgb[r0 + t, c0:c1 + 1] = rgb[r1 - t, c0:c1 + 1] = red
            rgb[r0:r1 + 1, c0 + t] = rgb[r0:r1 + 1, c1 - t] = red
    return Image.fromarray(rgb)


def main():
    # Command-line options.
    p = argparse.ArgumentParser()
    p.add_argument('idx', type=int, nargs='*', help='image indices (0-999)')
    p.add_argument('--images', help='file of indices, e.g. benchmarks/images.txt')
    p.add_argument('--n', type=int, default=0, help='patch size N (0 = no patch)')
    p.add_argument('--position', default='center', help='"center" or "ROW,COL"')
    p.add_argument('--out-dir', default=os.path.join(ROOT, 'plots', 'images'))
    args = p.parse_args()

    # X = the images, y = the correct digit of each image.
    X = np.load(os.path.join(DATA, 'X_eran.npy'))
    y = np.load(os.path.join(DATA, 'y_eran.npy'))
    # Images given directly, plus the ones listed in the --images file.
    indices = args.idx + (read_indices(args.images) if args.images else [])
    if not indices:
        p.error('give image indices or --images')

    # Where the patch goes: centered, or at the given "ROW,COL".
    if args.position == 'center':
        row, col = center_position(args.n)
    else:
        row, col = map(int, args.position.split(','))

    # Create the output folder if needed, then save one PNG per image.
    os.makedirs(args.out_dir, exist_ok=True)
    for i in indices:
        path = os.path.join(args.out_dir, f'img{i}_label{int(y[i])}_N{args.n}_r{row}_c{col}.png')
        render(X[i, 0], args.n, row, col).save(path)
        print(f'image {i}: label {int(y[i])}  ->  {path}')


if __name__ == '__main__':
    main()
