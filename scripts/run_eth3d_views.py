"""python scripts/run_eth3d_views.py <test root> <views choices.json> <output prefix>     the DashPairMatcher rows, each at its chosen size and threshold"""
import json
import subprocess
import sys

root, choices, prefix = sys.argv[1:]
groups = {}
for c, (side, t, _) in json.load(open(choices)).items():
    groups.setdefault((side, t), []).append(c)
for (side, t), c in groups.items():
    subprocess.run([sys.executable, "-m", "ssbench.bench_views", "--root", root, "--side", str(side), "--kpts", "8192", "--estimators", f"poselib10k {t}", "--configs", *c,
                    "--out", f"{prefix}_{side}_{t}.json"], check=True)
