#!/usr/bin/env bash
# Phase 4/5 comparison on the hard set of one network: every image at size N that the (verified/timeout)
# it runs run_patch.py once, then split_patch.py once per image
#  hard_set.sh runs all three methods: baseline (copied from the sweep), alpha-beta-CROWN's input split and our split
# input split (sb), split-middle, split-sens.
#   patch/hard_set.sh NET N [TIMEOUT]
# Stop with an error if a variable was never set (catches typos).
set -u
# $1, $2, $3 are the command-line arguments; ${3:-120} means "use 120 if it is missing".
NET=$1; N=$2; T=${3:-120}
# Project folder (one level above this script), the Python to use, and the results folder.
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$ROOT/alpha-beta-CROWN/.venv/bin/python}
R=${RESULTS:-$ROOT/results}
# awk reads the baseline CSV: column 4 = N, column 7 = result, column 2 = image.
# Keep the images at this N that were not falsified; tr puts them all on one line.
IMGS=$(awk -F, -v n="$N" 'NR>1 && $4==n && $7!="falsified"{print $2}' "$R/baseline_$NET.csv" | tr '\n' ' ')
echo "$NET N=$N hard images: $IMGS"
# Copy the header and those same rows into the hard-set baseline file.
awk -F, -v n="$N" 'NR==1 || ($4==n && $7!="falsified")' "$R/baseline_$NET.csv" > "$R/hard_baseline_$NET.csv"
# Method 2: alpha-beta-CROWN's own input splitting, switched on with --set.
# ${BATCH:+...} adds the text only if BATCH is set.
"$PY" "$ROOT/patch/run_patch.py" --nets "$NET" --img $IMGS --sizes "$N" --timeout "$T" --device "${DEVICE:-cpu}" \
    --set bab.branching.input_split.enable=true bab.branching.method=sb ${BATCH:+solver.batch_size=$BATCH} \
    --out "$R/hard_inputsplit_$NET.csv"
# Methods 3 and 4: our own splitting, with both heuristics (sens and middle).
"$PY" "$ROOT/patch/split_patch.py" --net "$NET" --img $IMGS --n "$N" --heuristic sens middle \
    --root-timeout 20 --split-depth 4 --node-timeout 10 --timeout "$T" --device "${DEVICE:-cpu}" ${BATCH:+--batch-size $BATCH} \
    --out "$R/hard_split_$NET.csv"
