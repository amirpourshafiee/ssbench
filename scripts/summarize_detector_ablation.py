import json, sys, numpy as np
files = sys.argv[1:]
res = {}
for f in files:
    try:
        d = json.load(open(f))
    except Exception:
        continue
    for src, agg in d["sources"].items():
        res.setdefault(src, {}).update(agg)
def m(d, keys, metric):
    v = [x for k in keys for x in d.get(k, {}).get(metric, []) if x == x]
    return 100 * np.mean(v) if v else float("nan")
R1 = [f"rot:{a}" for a in (15, 30, 45, 60)]; R2 = [f"rot:{a}" for a in (90, 135, 180)]
S1 = [f"scale:{s}" for s in (0.35, 0.5, 0.71)]; S2 = [f"scale:{s}" for s in (1.41, 2.0, 2.83)]
for src, agg in res.items():
    print(f"\n{src}: mean % | repeatability: rot 15-60 / rot 90-180 / zoom-out / zoom-in | matching score: same")
    for n in sorted(agg):
        d = agg[n]
        r = [m(d, g, "repeatability") for g in (R1, R2, S1, S2)]
        s = [m(d, g, "matching_score") for g in (R1, R2, S1, S2)]
        print(f"{n.replace('__alikedft_rot5',''):32s} " + " ".join(f"{x:5.1f}" for x in r) + "  | " + " ".join(f"{x:5.1f}" for x in s))
