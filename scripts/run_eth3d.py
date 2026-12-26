"""SSBENCH_XFEAT_DIR=<clone> python scripts/run_eth3d.py tune <root> <cache> <out.json> <choices.json>
SSBENCH_XFEAT_DIR=<clone> python scripts/run_eth3d.py test <root> <cache> <out.json> <choices.json>
Everything in docs/eth3d_protocol.md except the DashPairMatcher rows, which bench_views runs. Resumable."""
import json
import subprocess
import sys

SIZES, THRESHOLDS, RATIOS = (1024, 1600), ("0.5", "1", "1.5", "2.5", "4"), ("ratio0.8", "ratio0.9", "ratio0.95")
# row of the table: (extractor, keypoint budgets, matchers), among which the tuning scenes choose
ROWS = {
    "ALIKED + LightGlue": ("aliked", (2048,), ("lightglue",)),
    "XFeat + LighterGlue": ("xfeat", (4096,), ("lighterglue",)),
    "ALIKED, ratio test": ("aliked", (2048,), RATIOS),
    "RootSIFT": ("rootsift", (2048, 8192), RATIOS),
    "DSP-SIFT": ("dspsift", (2048, 8192), RATIOS),
    "ORB": ("orb", (2048, 8192), RATIOS),
    "AKAZE": ("akaze", (2048, 8192), RATIOS),
    "SURF": ("surf", (2048, 8192), RATIOS),
    "SURF, 128 numbers": ("surf128", (2048, 8192), RATIOS),
    "step 1: RootSIFT upright 8192, ratio test": ("rootsift_upright", (8192,), RATIOS),
    "step 2: + AdaLAM": ("rootsift_upright", (8192,), ("adalam",)),
    "step 3: + DASH detector": ("dash_rootsift_upright", (8192,), ("adalam",)),
    "step 4: + DASH descriptor = DASH": ("dash_upright", (8192,), ("adalam",)),
    "DASH, ratio test instead of AdaLAM": ("dash_upright", (8192,), RATIOS),
    "DASH, an orientation per keypoint": ("dash", (8192,), ("adalam",)),
    "DASH, 2048 keypoints": ("dash_upright", (2048,), ("adalam",)),
}


def variants(row):
    e, budgets, how = ROWS[row]
    return [f"{e}_{s}_{k}|{h}" for s in SIZES for k in budgets for h in how]


def choose(res, n, score):
    """The method and threshold of every row with the best score; all candidates must cover all n pairs."""
    best = {}
    for row in ROWS:
        c = [(m, t) for m in variants(row) for t in THRESHOLDS]
        s = []
        for m, t in c:
            r = res[f"{m}|poselib10k {t}"]
            if len(r) != n:
                raise ValueError(f"{m} at {t} px is incomplete")
            s.append(score([r[str(i)][1:] for i in range(n)]))
        k = max(range(len(c)), key=s.__getitem__)
        best[row] = [*c[k], round(s[k], 2)]
    return best


def main():
    what, root, cache, out, choices = sys.argv[1:]
    b = [sys.executable, "-m", "ssbench.bench_xfeat"]
    if what == "tune":
        jobs = [(list(dict.fromkeys(m for r in ROWS for m in variants(r))), list(THRESHOLDS))]
    else:
        jobs = [([m], [t]) for m, t, _ in json.load(open(choices)).values()]
    subprocess.run(b + ["extract", "--root", root, "--cache", cache, "--configs", *dict.fromkeys(m.split("|")[0] for j, _ in jobs for m in j)], check=True)
    for m, t in jobs:
        # one match order is enough to choose among settings; test scores average three
        subprocess.run(b + ["run", "--orders", "1" if what == "tune" else "3", "--root", root, "--cache", cache, "--out", out, "--estimator", "poselib10k", "--thresholds", *t, "--methods", *m], check=True)
    if what == "tune":
        import numpy as np

        from ssbench.data import find_pairs_file, load_pairs
        from ssbench.metrics import resampled_auc

        n = len(load_pairs(find_pairs_file(root)))
        score = lambda e: float(100 * np.mean([resampled_auc(np.array(e, float)[:, o].copy(), np.arange(n)[None], (5, 10, 20)) for o in range(len(e[0]))]))
        c = choose(json.load(open(out)), n, score)
        json.dump(c, open(choices, "w"), indent=1)
        for r, v in c.items():
            print(f"{r:44s} {v[0]:36s} {v[1]:>4s} px   mean AUC on the tuning scenes {v[2]:.1f}")


if __name__ == "__main__":
    main()
