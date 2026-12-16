#!/bin/bash
# Full MegaDepth-1500 run. Per extractor: (1) fill the feature cache in its own process (big transient memory),
# (2) evaluate matchers and estimators in a second process. Both steps are resumable, so a retry continues where it stopped.
cd "$(dirname "$0")/.." || exit 1
# Usage: MEGADEPTH_ROOT=<extracted megadepth1500 dir> [WORK=<scratch dir, default ./work>] bash scripts/run_md1500_full.sh
: "${MEGADEPTH_ROOT:?set MEGADEPTH_ROOT to the extracted MegaDepth-1500 directory}"
WORK=${WORK:-work}
mkdir -p "$WORK"
OUT=$WORK/md1500_full_1600.json
BASE="--root $MEGADEPTH_ROOT --n-pairs 0 --max-side 1600 --max-kpts 2048 --cache-dir $WORK/feat_cache"
EVAL="$BASE --out $OUT --resume --magsac-thresholds 0.25 0.5 1.0 2.0 --ransac-thresholds 0.5 1.0 2.0 --checkpoint-every 100"
try3 () {
  for attempt in 1 2 3; do
    "$@" && return 0
    echo "failed (attempt $attempt): $*"; sleep 5
  done
  echo "GIVING UP: $*"; exit 1
}
for ext in aliked disk; do
  try3 env PYTHONPATH=src python3 -m ssbench.bench_megadepth $BASE --extractors $ext --extract-only
done
try3 env PYTHONPATH=src python3 -m ssbench.bench_megadepth $EVAL --configs sift+ratio0.8 rootsift+ratio0.8 rootsift+lightglue
try3 env PYTHONPATH=src python3 -m ssbench.bench_megadepth $EVAL --configs aliked+ratio0.9 aliked+lightglue
try3 env PYTHONPATH=src python3 -m ssbench.bench_megadepth $EVAL --configs disk+ratio0.8 disk+lightglue
echo ALL_DONE
