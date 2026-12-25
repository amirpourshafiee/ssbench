"""Full LightGlue training on DASH descriptors, on a rented GPU at modal.com (billed per second; needs an account).

  modal run scripts/modal_lightglue.py --check            one scene and 20 steps, to prove that everything works
  SSBENCH_GPU= modal run scripts/modal_lightglue.py --check   the same without a GPU (Modal wants a payment method for any GPU)
  modal run scripts/modal_lightglue.py --bench            speed and memory at the real batch size, after --check
  modal run --detach scripts/modal_lightglue.py           about 165 scenes, then the full training; continues from its checkpoint when interrupted
  modal volume get ssbench-lightglue ckpt.npz .           fetch the weights
  modal volume delete ssbench-lightglue                   stop paying for storage

Posed MegaDepth scenes come from the Hugging Face copy yslan/3dscene_megadepth (109 GB; read one at a time, never all stored).
"""
import os
import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
HUB = "https://huggingface.co/datasets/yslan/3dscene_megadepth"
VAL = "5003 0151 0037 0121 0041 0307 0177 0102".split()  # the same validation scenes as in the small run
# MegaDepth-1500's own scenes, and those that overlap the Image Matching Challenge, stay out of training
SKIP = set("0015 0022 0008 0019 0021 0024 0025 0032 0063 1589".split())
HOURS, STEPS, BATCH = 3, 20000, 32  # measured: 0.24 s per step on an A100 (1.3 hours), 0.62 on an A10. One retry, so at most 6 GPU hours
KPTS, TRAIN_KPTS = 2048, 1024  # stored per photo, and drawn from them at each step: 24 GB does not hold 32 pairs of 2048 with a loss on every layer

app = modal.App("ssbench-lightglue")
vol = modal.Volume.from_name("ssbench-lightglue", create_if_missing=True)
image = (modal.Image.debian_slim("3.13").apt_install("g++", "git", "curl")
         .pip_install("torch==2.15.0", "kornia==0.9.2", "numpy==2.5.3", "opencv-python-headless==5.0.0.93", "scipy", "pillow", "pybind11", "OpenEXR")
         .add_local_dir(REPO, "/repo", copy=True, ignore=["work", "results", "checkpoints", ".git", "**/__pycache__", "**/*.so"])
         .run_commands("cd /repo && bash scripts/build_native.sh").env({"PYTHONPATH": "/repo/src"}))


@app.function(image=image, volumes={"/vol": vol}, cpu=2, memory=8192, timeout=3600, max_containers=20, retries=2)
def features(scene, n_pairs, seed):
    from ssbench.lg_train import _extract_scene

    Path("/vol/data").mkdir(exist_ok=True)
    Path("/tmp/s").mkdir(exist_ok=True)
    if Path(f"/vol/data/{scene}.npz").exists():
        return scene, "cached"
    subprocess.run(f"curl -sfL --retry 5 {HUB}/resolve/main/{scene}.tar | tar x -C /tmp/s", shell=True, check=True, executable="/bin/bash")
    r = _extract_scene((f"/tmp/s/{scene}", "/tmp", n_pairs, KPTS, seed))
    if Path(f"/tmp/{scene}.npz").exists():
        subprocess.run(["mv", f"/tmp/{scene}.npz", "/vol/data/"], check=True)
    subprocess.run(["rm", "-rf", f"/tmp/s/{scene}"], check=True)
    vol.commit()
    return r


@app.function(image=image, volumes={"/vol": vol}, gpu=os.environ.get("SSBENCH_GPU", "A100") or None, cpu=4, memory=32768, timeout=HOURS * 3600, retries=1)
def train(scenes, steps, batch, name):
    import json

    vol.reload()
    json.dump(scenes, open("/vol/data/scenes.json", "w"))
    subprocess.run(f"python -m ssbench.lg_train train --data /vol/data --warm /repo/src/ssbench/dash/lightglue_warm.npz --out /vol/{name}.pt --steps {steps} --batch {batch} "
                   f"--kpts {TRAIN_KPTS} --workers 4 --warmup {min(500, steps // 4)} --val-every {min(1000, steps)} --val-pairs 400", shell=True, check=True)
    vol.commit()


@app.function(image=image, volumes={"/vol": vol}, gpu=os.environ.get("SSBENCH_GPU", "A100") or None, cpu=4, memory=32768, timeout=900)
def speed(batch):
    """Seconds per step and peak memory of real training steps, and seconds to load a batch, on the pairs that the check left behind."""
    import time

    import torch

    from ssbench import lg_train as L

    T = L.Pairs("/vol/data", TRAIN_KPTS, True)
    T.idx = T.idx * (1 + 8 * batch * 4 // len(T.idx))
    dl = iter(torch.utils.data.DataLoader(T, batch, shuffle=True, num_workers=4))
    next(dl)
    t = time.time()
    B = [next(dl) for _ in range(12)]
    load = (time.time() - t) / 12
    m = L.new_model().cuda().requires_grad_(True)
    opt = torch.optim.AdamW(m.parameters(), 1e-6)
    for i in range(40):
        if i == 10:
            torch.cuda.synchronize()
            t = time.time()
        b = L.to(B[i % 12], "cuda")
        with torch.autocast("cuda", torch.bfloat16):
            o = L.forward(m, b)
        L.total_loss(o, b["gt0"], b["gt1"]).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    return dict(gpu=torch.cuda.get_device_name(), batch=batch, s_per_step=(time.time() - t) / 30, load_s=load, peak_gb=torch.cuda.max_memory_allocated() / 1e9)


@app.function(image=image, volumes={"/vol": vol}, cpu=.25, timeout=10 * 3600)
def everything(scenes):
    """Runs on Modal, so that closing the computer that started it changes nothing."""
    done = []
    for r in features.starmap([(s, 300, i) for i, s in enumerate(scenes)], order_outputs=False, return_exceptions=True):
        done.append(r)
        print(len(done), r, flush=True)
    vol.reload()
    n = len(list(Path("/vol/data").glob("*.npz")))
    if n < .8 * len(scenes):
        raise RuntimeError(f"only {n} of {len(scenes)} scenes are ready, so no GPU was started")
    train.remote(scenes, STEPS, BATCH, "ckpt")


@app.local_entrypoint()
def main(check: bool = False, bench: bool = False):
    import json
    import urllib.request

    if bench:
        return print(speed.remote(BATCH))
    if check:
        print(features.remote("0016", 40, 0), features.remote("0102", 40, 1))
        # one scene to train on, and the rest of the list is there only to fill the validation split
        return train.remote(["0016"] + ["none"] * (len(VAL) - 1) + ["0102"], 20, 4, "check")
    files = json.load(urllib.request.urlopen("https://huggingface.co/api/datasets/yslan/3dscene_megadepth/tree/main"))
    names = [f["path"][:-4] for f in files if f["path"].endswith(".tar")]
    scenes = [s for s in names if s not in SKIP and s not in VAL] + VAL
    print(len(scenes), "scenes; missing from the copy:", [s for s in VAL if s not in names])
    print("started", everything.spawn(scenes).object_id)
