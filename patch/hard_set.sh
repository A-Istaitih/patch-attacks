#!/usr/bin/env bash
# Phase 4/5 comparison on the hard set of one network: every image at size N that the
# baseline did not falsify. Methods: baseline (copied from the sweep), alpha-beta-CROWN
# input split (sb), split-middle, split-sens.
#   patch/hard_set.sh NET N [TIMEOUT]
set -u
NET=$1; N=$2; T=${3:-120}
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$ROOT/alpha-beta-CROWN/.venv/bin/python}
R=${RESULTS:-$ROOT/results}
IMGS=$(awk -F, -v n="$N" 'NR>1 && $4==n && $7!="falsified"{print $2}' "$R/baseline_$NET.csv" | tr '\n' ' ')
echo "$NET N=$N hard images: $IMGS"
awk -F, -v n="$N" 'NR==1 || ($4==n && $7!="falsified")' "$R/baseline_$NET.csv" > "$R/hard_baseline_$NET.csv"
"$PY" "$ROOT/patch/run_patch.py" --nets "$NET" --img $IMGS --sizes "$N" --timeout "$T" --device "${DEVICE:-cpu}" \
    --set bab.branching.input_split.enable=true bab.branching.method=sb ${BATCH:+solver.batch_size=$BATCH} \
    --out "$R/hard_inputsplit_$NET.csv"
"$PY" "$ROOT/patch/split_patch.py" --net "$NET" --img $IMGS --n "$N" --heuristic sens middle \
    --root-timeout 20 --split-depth 4 --node-timeout 10 --timeout "$T" --device "${DEVICE:-cpu}" ${BATCH:+--batch-size $BATCH} \
    --out "$R/hard_split_$NET.csv"
