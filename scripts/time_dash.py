"""Extraction and matching time, side by side on this machine: PYTHONPATH=src python scripts/time_dash.py --root <dir>"""
import argparse,json,time
import numpy as np,torch
from pathlib import Path
from ssbench.data import find_pairs_file,load_pairs,subsample
from ssbench.features import get_extractor,load_image
from ssbench.matching import LightGlueMatcher,lightglue_family,match_ratio_mnn
ap=argparse.ArgumentParser();ap.add_argument("--root",required=True);R=Path(ap.parse_args().root);P=subsample(load_pairs(find_pairs_file(R)),16,7);out={}
for side in (1024,1600):
    I=[(load_image(R/"images"/p.name0,side)[0],load_image(R/"images"/p.name1,side)[0]) for p in P]
    for e in ("rootsift","dash","aliked","dash_rootsift"):
        x=get_extractor(e,2048);x.extract(I[0][0]);T=[];F=[]
        for a,b in I:
            t=time.perf_counter();f=x.extract(a);g=x.extract(b);T.append((time.perf_counter()-t)/2);F.append((f,g))
        ms={"ratio":lambda f,g:match_ratio_mnn(f.descriptors,g.descriptors,.9)}
        if lightglue_family(e): ms["lightglue"]=LightGlueMatcher(lightglue_family(e)).match
        r={"extract_ms":1e3*float(np.median(T))}
        for n,m in ms.items():
            t=[]
            for f,g in F[:8]: s=time.perf_counter();m(f,g);t.append(time.perf_counter()-s)
            r[n+"_match_ms"]=1e3*float(np.median(t))
        out[f"{e}@{side}"]=r;print(e,side,{k:round(v) for k,v in r.items()},flush=True)
json.dump({"threads":torch.get_num_threads(),"images":32,"max_kpts":2048,"times":out},open("results/dash_timing.json","w"),indent=1)
