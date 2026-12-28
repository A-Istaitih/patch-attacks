"""Paths and helpers shared by the patch scripts."""

import os
import sys

# __file__ is the path of this file. dirname() removes the last part of a path, so
# calling it twice goes from .../patch/common.py up to the project folder.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# os.path.join glues folder names together with the right separator ("/").
ABCROWN_DIR = os.path.join(ROOT, 'alpha-beta-CROWN', 'complete_verifier')
PATCH_DIR = os.path.join(ROOT, 'patch')
CONFIG_DIR = os.path.join(PATCH_DIR, 'configs')
BENCH_DIR = os.path.join(ROOT, 'benchmarks')
RESULTS_DIR = os.path.join(ROOT, 'results')

# The three neural networks used in all the experiments.
NETS = ['mnist_6_100', 'mnist_9_200', 'mnist_conv_small']


def use_abcrown_imports():
    """Make alpha-beta-CROWN's modules (arguments, model_defs, ...) importable."""
    # sys.path is the list of folders Python searches when it runs "import something".
    # Adding the folder at position 0 means it is searched first.
    if ABCROWN_DIR not in sys.path:
        sys.path.insert(0, ABCROWN_DIR)


def center_position(n, size=28):
    """Top-left corner of an N x N patch centered in the image."""
    # // is division without the remainder: for n=3, (28 - 3) // 2 = 12.
    r = (size - n) // 2
    # The patch is square and centered, so the row and the column are the same number.
    return r, r


# Read image numbers from a text file, separated by spaces, commas or new lines.
def read_indices(path):
    # "with" closes the file automatically when the block ends.
    with open(path) as f:
        # List comprehension: split the text into words and turn each one into an int.
        return [int(t) for t in f.read().replace(',', ' ').split()]
