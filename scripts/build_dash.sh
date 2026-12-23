#!/bin/bash
# Build the DASH extension in place (x86-64 with AVX2 only). Needs g++ and pybind11 (pip install pybind11).
# Everything else in ssbench works without it.
set -e
cd "$(dirname "$0")/.."
PY=${PYTHON:-python3}
case "$(uname -m)" in x86_64|amd64) ;; *) echo "DASH uses AVX2 and has no ARM version yet; this machine is $(uname -m)" >&2; exit 1;; esac
SUFFIX=$($PY -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
${CXX:-g++} -O3 -march=x86-64-v3 -ffast-math -fopenmp -std=c++17 -shared -fPIC -Wall \
  $($PY -m pybind11 --includes) native/dash/dash.cpp native/dash/bind.cpp -o "src/ssbench/dash/_dash$SUFFIX"
echo "built src/ssbench/dash/_dash$SUFFIX"
