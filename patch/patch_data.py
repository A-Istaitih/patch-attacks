"""Patch-perturbation data loader for alpha-beta-CROWN.

Used from a config as:
    data:
      dataset: Customized("/abs/path/patch/patch_data.py", "patch_mnist", idx=7, n=3, row=12, col=12)
    specification:
      type: box

Region: pixels outside the N x N patch at (row, col) are fixed to x; pixels
inside the patch range over the whole valid pixel range [0, 1] (in normalized
coordinates, using data.mean / data.std from the config).

Only the requested image is returned (batch of 1). alpha-beta-CROWN's box spec
indexes data_min/data_max by position, not by example index, so returning a
single image keeps X, labels and bounds aligned.
"""

import os

# numpy: arrays of numbers. torch (PyTorch): the same idea ("tensors") plus neural networks.
import numpy as np
import torch

# Part of alpha-beta-CROWN: holds the settings read from the config file.
import arguments

# MNIST images are 28 x 28 pixels.
IMG_SIZE = 28


# A leading underscore in a name means "internal helper, only used in this file".
def _eran_mnist_path():
    # arguments.py lives in complete_verifier/, next to datasets/.
    root = os.path.dirname(os.path.abspath(arguments.__file__))
    return os.path.join(root, 'datasets', 'eran', 'mnist_eran')


def load_mnist_eran():
    """The 1000 ERAN MNIST test images, unnormalized in [0, 1], shape (1000, 1, 28, 28)."""
    path = _eran_mnist_path()
    # X = the images, y = the correct digit of each image.
    X = np.load(os.path.join(path, 'X_eran.npy')).astype(np.float32)
    y = np.load(os.path.join(path, 'y_eran.npy')).astype(np.int64)
    # Convert the numpy arrays to PyTorch tensors.
    return torch.from_numpy(X), torch.from_numpy(y)


def patch_mask(n, row, col, size=IMG_SIZE):
    """Boolean (1, 1, size, size) mask that is True inside the N x N patch."""
    # Stop with an error if the patch would stick out of the image.
    if n < 0 or row < 0 or col < 0 or row + n > size or col + n > size:
        raise ValueError(f'Patch n={n} at ({row}, {col}) does not fit in a {size}x{size} image')
    # Start with all False. The shape is (batch, channels, height, width).
    mask = torch.zeros(1, 1, size, size, dtype=torch.bool)
    # "..." means "all the earlier dimensions"; row:row + n selects n rows starting at row.
    mask[..., row:row + n, col:col + n] = True
    return mask


def patch_bounds(x, n, row, col, mean, std):
    """Normalized (x, data_min, data_max) for an unnormalized image x of shape (1, 1, 28, 28)."""
    # True inside the patch, False outside.
    mask = patch_mask(n, row, col, x.shape[-1])
    # torch.where(cond, a, b) takes a where cond is True and b elsewhere.
    # Lowest allowed value: 0 inside the patch, the original pixel outside.
    lo = torch.where(mask, torch.zeros_like(x), x)
    # Highest allowed value: 1 inside the patch, the original pixel outside.
    hi = torch.where(mask, torch.ones_like(x), x)
    # A lambda is a small one-line function. This one normalizes pixels the way the network expects.
    norm = lambda t: (t - mean) / std
    return norm(x), norm(lo), norm(hi)


# Read the normalization numbers (mean, std) from the current config.
def _mean_std():
    # The config may hold a list such as [0.1307] or a plain number; return a float in both cases.
    def scalar(v):
        return float(v[0]) if isinstance(v, (list, tuple)) else float(v)
    return scalar(arguments.Config['data']['mean']), scalar(arguments.Config['data']['std'])


# alpha-beta-CROWN calls this function (its name is written in the config) to get the
# image and the region to verify.
def patch_mnist(spec, idx, n, row, col):
    del spec  # Epsilon is not used: the region is given by data_min/data_max.
    # Load all the images, then keep only number idx. Writing idx:idx + 1 instead of idx
    # keeps the batch dimension, so the shape is (1, 1, 28, 28).
    X_all, y_all = load_mnist_eran()
    x = X_all[idx:idx + 1]
    mean, std = _mean_std()
    X, data_min, data_max = patch_bounds(x, n, row, col, mean, std)
    # The dictionary that alpha-beta-CROWN expects.
    return {
        # the original image
        'X': X,
        # its correct digit
        'labels': y_all[idx:idx + 1],
        'runnerup': None,
        # highest and lowest allowed value of every pixel
        'data_max': data_max,
        'data_min': data_min,
        'eps': None,
        'norm': float('inf'),
        'target_label': None,
    }


def patch_mnist_rect(spec, idx, h, w, row, col):
    """Like patch_mnist, but for an h x w rectangle (used to grow a patch one row/column at a time)."""
    del spec
    # Same steps as patch_mnist, but the mask is h rows by w columns.
    X_all, y_all = load_mnist_eran()
    x = X_all[idx:idx + 1]
    mean, std = _mean_std()
    mask = torch.zeros_like(x, dtype=torch.bool)
    mask[..., row:row + h, col:col + w] = True
    lo = torch.where(mask, torch.zeros_like(x), x)
    hi = torch.where(mask, torch.ones_like(x), x)
    norm = lambda t: (t - mean) / std
    return {'X': norm(x), 'labels': y_all[idx:idx + 1], 'runnerup': None,
            'data_max': norm(hi), 'data_min': norm(lo), 'eps': None,
            'norm': float('inf'), 'target_label': None}


def patch_box(spec, path):
    """Arbitrary sub-box saved by patch/split_patch.py: a dict with x, lo, hi (unnormalized) and label."""
    del spec
    # Read the dictionary that split_patch.py saved to disk.
    d = torch.load(path)
    mean, std = _mean_std()
    norm = lambda t: (t - mean) / std
    x = torch.max(torch.min(d['x'], d['hi']), d['lo'])  # a point inside the sub-box
    return {'X': norm(x), 'labels': d['label'].view(1), 'runnerup': None,
            'data_max': norm(d['hi']), 'data_min': norm(d['lo']), 'eps': None,
            'norm': float('inf'), 'target_label': None}
