#!/usr/bin/env bash
# Phase 3 sweep: for one network, grow N = 1, 2, ... on the frozen images and
# stop after the first N at which no image is verified.
#   patch/sweep.sh NET TIMEOUT OUT_CSV [MAX_N] [extra run_patch.py args...]
set -u
NET=$1; TIMEOUT=$2; OUT=$3; MAXN=${4:-10}; shift 4 || shift $#
ROOT=$(cd "$(dirname "$0")/.." && pwd)
PY=${PY:-$ROOT/alpha-beta-CROWN/.venv/bin/python}
for N in $(seq 1 "$MAXN"); do
  "$PY" "$ROOT/patch/run_patch.py" --nets "$NET" --sizes "$N" --timeout "$TIMEOUT" \
      --device "${DEVICE:-cpu}" --out "$OUT" "$@"
  V=$(awk -F, -v net="$NET" -v n="$N" '$1==net && $4==n && $7=="verified"' "$OUT" | wc -l)
  echo "== $NET N=$N verified=$V"
  [ "$V" -eq 0 ] && break
done
