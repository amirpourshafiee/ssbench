"""gpu_head_to_head.py on rented NVIDIA GPUs at modal.com (billed per second; needs an account).

  SSBENCH_XFEAT_DIR=<clone> ETH3D_TEST=<eth3d test root> modal run scripts/modal_head_to_head.py --quick     T4, 3 pairs, to prove that everything works
  SSBENCH_XFEAT_DIR=<clone> ETH3D_TEST=<eth3d test root> modal run scripts/modal_head_to_head.py            T4, A10 and A100 timed; accuracy on all pairs on the A10

Results go to results/gpu_head_to_head_<gpu>.json. Nothing is stored at Modal except the container image, which holds the photos.
"""
import os
import subprocess
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parents[1]
app = modal.App("dashcv-head-to-head")
image = (modal.Image.debian_slim("3.13").apt_install("g++", "libgomp1", "git")
         .pip_install("torch==2.15.0", "kornia==0.9.2", "numpy", "opencv-python-headless==5.0.0.93", "scipy", "pillow", "pybind11", "poselib==2.0.5", "tqdm", "h5py", "OpenEXR", "torchvision")
         .run_commands("pip install --no-deps git+https://github.com/cvg/LightGlue.git",
                       "python -c \"from lightglue import ALIKED, LightGlue; ALIKED(); LightGlue('aliked')\"")
         .run_commands("python -c \"from kornia.feature import ALIKED, LightGlue; ALIKED.from_pretrained('aliked-n16'); LightGlue('aliked')\"")
         .env({"PYTHONPATH": "/repo/src", "SSBENCH_XFEAT_DIR": "/xfeat"}))
if modal.is_local():
    image = (image.add_local_dir(os.environ["SSBENCH_XFEAT_DIR"], "/xfeat", copy=True, ignore=[".git", "assets", "figs", "notebooks"])
             .add_local_dir(os.environ["ETH3D_TEST"], "/photos", copy=True)
             .add_local_dir(REPO, "/repo", copy=True, ignore=["work", "results", "checkpoints", "docs", "tests", ".git", "**/__pycache__", "**/*.so"])
             .run_commands("cd /repo && bash scripts/build_native.sh"))


@app.function(image=image, cpu=8, memory=24576, timeout=5400, retries=0, max_containers=3)
def job(args):
    r = subprocess.run("nvidia-smi --query-gpu=name,driver_version --format=csv,noheader; lscpu | grep 'Model name'; "
                       f"python scripts/gpu_head_to_head.py --root /photos --out /tmp/r.json {args}", shell=True, cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    return r.stdout[-9000:], Path("/tmp/r.json").read_text() if Path("/tmp/r.json").exists() else None


@app.local_entrypoint()
def main(quick: bool = False, gpus: str = "T4,A10,A100"):
    todo = {"T4": "--time-pairs 3 --accuracy --limit 6"} if quick else {g: "--accuracy" if g == "A10" else "" for g in gpus.split(",")}
    calls = {g: job.with_options(gpu=g).spawn(x) for g, x in todo.items()}
    for g, c in calls.items():
        log, res = c.get()
        print(f"===== {g}\n{log}", flush=True)
        if res:
            out = REPO / ("work/head_to_head_quick.json" if quick else f"results/gpu_head_to_head_{g.lower()}.json")
            out.parent.mkdir(exist_ok=True)
            out.write_text(res)
