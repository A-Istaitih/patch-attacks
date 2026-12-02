"""Paths and helpers shared by the patch scripts."""

import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ABCROWN_DIR = os.path.join(ROOT, 'alpha-beta-CROWN', 'complete_verifier')
PATCH_DIR = os.path.join(ROOT, 'patch')
CONFIG_DIR = os.path.join(PATCH_DIR, 'configs')
BENCH_DIR = os.path.join(ROOT, 'benchmarks')
RESULTS_DIR = os.path.join(ROOT, 'results')

NETS = ['mnist_6_100', 'mnist_9_200', 'mnist_conv_small']


def use_abcrown_imports():
    """Make alpha-beta-CROWN's modules (arguments, model_defs, ...) importable."""
    if ABCROWN_DIR not in sys.path:
        sys.path.insert(0, ABCROWN_DIR)


def center_position(n, size=28):
    """Top-left corner of an N x N patch centered in the image."""
    r = (size - n) // 2
    return r, r


def read_indices(path):
    with open(path) as f:
        return [int(t) for t in f.read().replace(',', ' ').split()]
