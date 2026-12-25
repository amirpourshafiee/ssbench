#!/usr/bin/env bash
# Usage: SSBENCH_XFEAT_DIR=<clone> bash scripts/run_imc.sh <root> <cache> <out.json> all          (validation: both sizes, every threshold)
#        SSBENCH_XFEAT_DIR=<clone> bash scripts/run_imc.sh <root> <cache> <out.json> <choices.json>   (test: the chosen size and threshold only)
set -euo pipefail
export PYTHONPATH=src
python3 - "$@" <<'P'
import json, subprocess, sys
root, cache, out, mode = sys.argv[1:]
METHODS = ["dash_upright_{}_8192|adalam", "dash3d_{}_2048|adalam", "rootsift_{}_2048|ratio0.8", "aliked_{}_2048|ratio0.9", "xfeat_{}_4096|mnn", "xfeat_star_{}_10000|star",
           "xfeat_{}_4096|lighterglue", "aliked_{}_2048|lightglue"]
if mode == "all":
    jobs = [([m.format(s) for m in METHODS for s in (1024, 1600)], ["0.5", "1", "1.5", "2.5", "4"])]
else:
    jobs = [([m], [t]) for m, t in json.load(open(mode)).values()]
b = [sys.executable, "-m", "ssbench.bench_xfeat"]
for m, _ in jobs:
    subprocess.run(b + ["extract", "--root", root, "--cache", cache, "--configs", *dict.fromkeys(x.split("|")[0] for x in m)], check=True)
for m, t in jobs:
    subprocess.run(b + ["run", "--root", root, "--cache", cache, "--out", out, "--estimator", "poselib10k", "--thresholds", *t, "--methods", *m], check=True)
P
