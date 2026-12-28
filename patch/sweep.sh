#!/usr/bin/env bash
# Phase 3 sweep: for one network, grow N = 1, 2, ... on the frozen images and
# stop after the first N at which no image is verified.  run_patch.py, once per patch size N
#   patch/sweep.sh NET TIMEOUT OUT_CSV [MAX_N] [extra run_patch.py args...]
# Stop with an error if a variable was never set (catches typos).
set -u
# $1, $2, ... are the command-line arguments; ${4:-10} means "use 10 if it is missing".
# "shift 4" removes the first four, so that "$@" holds only the extra arguments.
NET=$1; TIMEOUT=$2; OUT=$3; MAXN=${4:-10}; shift 4 || shift $#
# Project folder (one level above this script) and the Python to use.
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$ROOT/alpha-beta-CROWN/.venv/bin/python}
# Try patch sizes 1, 2, 3, ... up to MAXN.
for N in $(seq 1 "$MAXN"); do
  "$PY" "$ROOT/patch/run_patch.py" --nets "$NET" --sizes "$N" --timeout "$TIMEOUT" \
      --device "${DEVICE:-cpu}" --out "$OUT" "$@"
  # Count the verified rows for this network (column 1) and this N (column 4).
  V=$(awk -F, -v net="$NET" -v n="$N" '$1==net && $4==n && $7=="verified"' "$OUT" | wc -l)
  echo "== $NET N=$N verified=$V"
  # Nothing verified at this size: stop, larger patches are only harder.
  [ "$V" -eq 0 ] && break
done
