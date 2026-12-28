#!/usr/bin/env bash
# Phase 3 re-run on the GPU at the plan's 900 s limit, then the hard-set comparison.
# Writes to results_gpu900/ so the 120 s CPU results in results/ stay untouched.
#   patch/run_gpu900.sh            (run inside tmux; re-running resumes)
# Stop with an error if a variable was never set (catches typos).
#sweep.sh 3 times, then hard_set.sh 3 times (one per network)
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)
# "export" passes these settings on to the scripts started below.
export DEVICE=cuda RESULTS=$ROOT/results_gpu900 OMP_NUM_THREADS=1
# Time limit per instance, in seconds.
T=900
mkdir -p "$RESULTS"
cd "$ROOT"

# Stage A: grow N until no image verifies (max N per network as an upper limit).
patch/sweep.sh mnist_6_100      $T "$RESULTS/baseline_mnist_6_100.csv"      7
patch/sweep.sh mnist_9_200      $T "$RESULTS/baseline_mnist_9_200.csv"      6
patch/sweep.sh mnist_conv_small $T "$RESULTS/baseline_mnist_conv_small.csv" 9

# Stage B: the same hard sizes as the 120 s study, every method at 900 s.
patch/hard_set.sh mnist_6_100      4 $T
patch/hard_set.sh mnist_9_200      3 $T
patch/hard_set.sh mnist_conv_small 6 $T
echo "ALL DONE $(date)"
