#!/bin/bash
# Full MegaDepth-1500 benchmark on a Mac (CPU only, native macOS). Re-runnable: every step resumes where it stopped.
#
# UNTESTED ON macOS. This script was written and its shell syntax checked on Linux; it has never been run on a Mac. Expect to
# fix small things (paths, package versions, the download), and treat any timing in the README as an estimate, not a measurement.
#
#   bash scripts/run_on_mac.sh                 # all 1500 pairs, 1600 px, 2048 keypoints (hours)
#   SSBENCH_N_PAIRS=100 bash scripts/run_on_mac.sh   # quick check first, to time your machine (features are reused by the full run)
#
# Environment variables (all optional):
#   SSBENCH_N_PAIRS  number of pairs, 0 = all (default 0)
#   SSBENCH_THREADS  torch CPU threads (default: number of performance cores)
#   SSBENCH_ZIP      path of an already downloaded megadepth1500.zip (skips the download)
#   SSBENCH_PYTHON   python interpreter to use (skips creating .venv and installing packages)
#   SSBENCH_WORK     where data, caches and results go (default: <repo>/work)
#   SSBENCH_FORCE=1  continue even if the disk space check fails
#
# Needs: about 9 GB free disk, Python 3.10 or newer, and ideally 16 GB of memory. The ALIKED and DISK extractors peak
# at about 6 GB on the three 1600 x 1600 images, so close memory-hungry apps. Not tuned for the Apple GPU (MPS):
# everything runs on the CPU, the same way as the published results.

set -u
cd "$(dirname "$0")/.." || exit 1
REPO=$(pwd)
WORK="${SSBENCH_WORK:-$REPO/work}"
N_PAIRS="${SSBENCH_N_PAIRS:-0}"
URL="https://cvg-data.inf.ethz.ch/megadepth/megadepth1500.zip"
mkdir -p "$WORK"
echo "NOTE: scripts/run_on_mac.sh has not been tested on macOS. Please report or fix what breaks."
LOG="$WORK/run_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

say () { echo "[$(date +%H:%M:%S)] $*"; }
die () { say "ERROR: $*"; exit 1; }

# ---------------------------------------------------------------- machine checks
OS=$(uname -s); ARCH=$(uname -m)
say "machine: $OS $ARCH"
if [ "$OS" = "Darwin" ]; then
  MEM_GB=$(( $(sysctl -n hw.memsize) / 1073741824 ))
  PERF=$(sysctl -n hw.perflevel0.physicalcpu 2>/dev/null || sysctl -n hw.physicalcpu)
  CHIP=$(sysctl -n machdep.cpu.brand_string 2>/dev/null)
else
  MEM_GB=$(( $(awk '/MemTotal/ {print $2}' /proc/meminfo) / 1048576 )); PERF=$(nproc); CHIP="(not a Mac)"
fi
THREADS="${SSBENCH_THREADS:-$PERF}"
export SSBENCH_THREADS="$THREADS"
say "chip: $CHIP, memory: ${MEM_GB} GB, torch threads: $THREADS"
if [ "$MEM_GB" -lt 12 ]; then
  say "WARNING: ${MEM_GB} GB of memory. ALIKED and DISK peak near 6 GB on the 1600 x 1600 images. macOS will swap instead of"
  say "         killing the job, so it should finish, but slowly while swapping. Close other apps."
fi
FREE_GB=$(( $(df -k "$WORK" | awk 'NR==2 {print $4}') / 1048576 ))
say "free disk where results go: ${FREE_GB} GB (needs about 9)"
if [ "$FREE_GB" -lt 9 ] && [ "${SSBENCH_FORCE:-0}" != "1" ]; then
  die "less than 9 GB free. Free some space, point SSBENCH_WORK at another disk, or set SSBENCH_FORCE=1."
fi

# ---------------------------------------------------------------- python environment
if [ -n "${SSBENCH_PYTHON:-}" ]; then
  PY="$SSBENCH_PYTHON"
else
  BASEPY=$(command -v python3.13 || command -v python3.12 || command -v python3.11 || command -v python3.10 || command -v python3) || die "no python3 found"
  "$BASEPY" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || die "$BASEPY is older than 3.10. Install a newer Python (for example: brew install python@3.12)."
  PY="$REPO/.venv/bin/python"
  if [ ! -x "$PY" ]; then
    say "creating .venv with $("$BASEPY" --version)"
    "$BASEPY" -m venv "$REPO/.venv" || die "venv creation failed"
  fi
  if ! "$PY" -c 'import cv2, torch, kornia, numpy, skimage' 2>/dev/null; then
    say "installing packages (pinned versions first)"
    "$PY" -m pip install -q --upgrade pip
    if ! "$PY" -m pip install -q -r "$REPO/requirements-lock.txt"; then
      say "pinned install failed for this Python, falling back to the newest versions (results may differ slightly)"
      "$PY" -m pip install -q -r "$REPO/requirements.txt" || die "package install failed"
    fi
  fi
fi
"$PY" - <<'EOF' | tee "$WORK/versions.txt"
import sys, cv2, numpy, torch, kornia
print("python", sys.version.split()[0], "| opencv", cv2.__version__, "| numpy", numpy.__version__, "| torch", torch.__version__, "| kornia", kornia.__version__)
EOF
export PYTHONPATH="$REPO/src"

# ---------------------------------------------------------------- dataset
DATA="$WORK/data"; ROOT="$DATA/extract/megadepth1500"
if [ ! -f "$ROOT/pairs_calibrated.txt" ]; then
  mkdir -p "$DATA"
  ZIP="${SSBENCH_ZIP:-$DATA/megadepth1500.zip}"
  if [ ! -f "$ZIP" ]; then
    say "downloading MegaDepth-1500 (about 1.4 GB). The server answers 429 when busy, so this retries patiently."
    ok=0
    for i in $(seq 1 30); do
      say "download attempt $i"
      if curl -f -sS -L -C - -m 3600 -o "$DATA/megadepth1500.zip.part" "$URL"; then ok=1; break; fi
      sleep 90
    done
    [ "$ok" = 1 ] || die "download failed; download $URL yourself and set SSBENCH_ZIP"
    mv "$DATA/megadepth1500.zip.part" "$ZIP"
  fi
  if [ "$OS" = "Darwin" ]; then SIZE=$(stat -f %z "$ZIP"); else SIZE=$(stat -c %s "$ZIP"); fi
  [ "$SIZE" -gt 1000000000 ] || die "$ZIP is only $SIZE bytes, probably an error page. Delete it and retry."
  say "extracting (skipping the depth maps, which are not used)"
  mkdir -p "$DATA/extract"
  unzip -q -o "$ZIP" -x '*/depths/*' -d "$DATA/extract" || die "unzip failed"
fi
[ -f "$ROOT/pairs_calibrated.txt" ] || die "expected $ROOT/pairs_calibrated.txt after extraction"
say "dataset ready: $(wc -l < "$ROOT/pairs_calibrated.txt") pairs"

# ---------------------------------------------------------------- run
CACHE="$WORK/feat_cache"; RES="$WORK/results"; mkdir -p "$RES"
OUT="$RES/md1500_n${N_PAIRS}_1600.json"
BASE="--root $ROOT --n-pairs $N_PAIRS --max-side 1600 --max-kpts 2048 --cache-dir $CACHE"
EVAL="$BASE --out $OUT --resume --magsac-thresholds 0.25 0.5 1.0 2.0 --ransac-thresholds 0.5 1.0 2.0 --checkpoint-every 100"

try3 () {
  for attempt in 1 2 3; do
    "$@" && return 0
    say "failed (attempt $attempt): $*"; sleep 5
  done
  die "giving up on: $*"
}

T0=$(date +%s)
# 1. Extraction of the two heavy learned extractors, each in its own process so memory is returned to the system.
for ext in aliked disk; do
  say "extracting $ext features"
  try3 "$PY" -m ssbench.bench_megadepth $BASE --extractors $ext --extract-only
done
# 2. Matching and pose estimation. SIFT and RootSIFT features are extracted on the fly (fast).
say "evaluating SIFT and RootSIFT"
try3 "$PY" -m ssbench.bench_megadepth $EVAL --configs sift+ratio0.8 rootsift+ratio0.8 rootsift+lightglue
say "evaluating ALIKED"
try3 "$PY" -m ssbench.bench_megadepth $EVAL --configs aliked+ratio0.9 aliked+lightglue
say "evaluating DISK"
try3 "$PY" -m ssbench.bench_megadepth $EVAL --configs disk+ratio0.8 disk+lightglue
say "all configs finished in $(( ($(date +%s) - T0) / 60 )) minutes of this session"

# 3. Report
"$PY" -m ssbench.analysis "$OUT" | tee "$RES/md1500_n${N_PAIRS}_1600_report.md"
say "results: $OUT"
say "compare with the published table in README.md (63.5 / 58.3 / 55.9 ... AUC@5 for 1500 pairs on the original Linux run)"
