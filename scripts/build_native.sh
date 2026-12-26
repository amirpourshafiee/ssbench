#!/bin/bash
# Build the optional C++ extension in place. Needs a C++17 compiler and pybind11 (pip install pybind11).
# x86-64: AVX2. ARM (Apple silicon, ARM Linux): the same code through SIMDe, downloaded once at a fixed commit.
# setup.py runs this script too, with OUT set, so pip builds the same thing.
# Without it every function falls back to its Python version.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
CXX=${CXX:-c++}
FLAGS="-O3 -ffast-math -std=c++17 -shared -fPIC -Wall -Inative"
case "$(uname -m)" in
  x86_64|amd64) FLAGS="$FLAGS -march=x86-64-v3" ;;
  *) SIMDE=0e585dab9f3cc051bb7aee516d8875340417107d
     if [ ! -f native/simde/x86/avx2.h ]; then
       tmp=$(mktemp -d); git -C "$tmp" init -q
       git -C "$tmp" fetch -q --depth 1 https://github.com/simd-everywhere/simde-no-tests "$SIMDE"
       git -C "$tmp" checkout -q FETCH_HEAD; mkdir -p native/simde; cp -R "$tmp"/. native/simde/; rm -rf native/simde/.git "$tmp"
     fi ;;
esac
[ "$(uname -s)" = Darwin ] && FLAGS="$FLAGS -undefined dynamic_lookup" || FLAGS="$FLAGS -pthread"
OUT=${OUT:-"src/dashcv/_native$($PY -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")"}
$CXX $FLAGS $($PY -m pybind11 --includes) native/dash.cpp native/core.cpp native/filters.cpp native/grow.cpp native/match_i8.cpp native/match_fast.cpp native/parallel.cpp native/bind.cpp -o "$OUT"
echo "built $OUT"
