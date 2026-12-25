"""DASH on rented NVIDIA GPUs at modal.com: the GPU tests, timing against the C++ version, and pose accuracy (billed per second; needs an account).

  python scripts/modal_gpu.py photos <megadepth1500 dir>    copy the photos that the job uses to work/modal_gpu_photos (once)
  modal run scripts/modal_gpu.py --gpus T4 --quick          the tests and 4 pairs, to prove that everything works
  modal run scripts/modal_gpu.py                            T4, A10 and A100: tests and 20 pairs each, and 200 pairs of pose accuracy on the A10

Results go to results/gpu_timing_<gpu>.json and results/gpu_accuracy_cuda.json. Nothing is stored at Modal except the container image.
"""
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PHOTOS = REPO / "work" / "modal_gpu_photos"

if __name__ == "__main__":  # `python scripts/modal_gpu.py photos <dir>`: needs no Modal
    sys.path.insert(0, str(REPO / "src"))
    from ssbench.data import find_pairs_file, load_pairs, subsample

    root = Path(sys.argv[2])
    pairs = load_pairs(find_pairs_file(root))
    names = sorted({n for p in subsample(pairs, 20, 7) + subsample(pairs, 200, 11) for n in (p.name0, p.name1)})
    for n in names:
        (PHOTOS / "images" / n).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(root / "images" / n, PHOTOS / "images" / n)
    shutil.copy(find_pairs_file(root), PHOTOS)
    raise SystemExit(f"{len(names)} photos in {PHOTOS}")

import modal

app = modal.App("ssbench-dash-gpu")
image = (modal.Image.debian_slim("3.13").apt_install("g++", "libgomp1")
         .pip_install("torch==2.15.0", "numpy", "opencv-python-headless==5.0.0.93", "scipy", "pillow", "pybind11", "pytest", "poselib==2.0.5")
         .env({"PYTHONPATH": "/repo/src:/repo/tests"})
         .add_local_dir(REPO, "/repo", copy=True, ignore=["work", "results", "checkpoints", ".git", "**/__pycache__", "**/*.so"])
         .run_commands("cd /repo && bash scripts/build_native.sh")
         .add_local_dir(PHOTOS, "/photos"))


@app.function(image=image, cpu=8, memory=16384, timeout=1200, retries=0, max_containers=3)
def job(gpu, pairs, accuracy):
    def sh(cmd):
        r = subprocess.run(cmd, shell=True, cwd="/repo", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        return f"$ {cmd}\n{r.stdout[-6000:]}\n"

    log = sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader; lscpu | grep 'Model name'")
    log += sh("python -m pytest -q tests/test_gpu.py -k cuda 2>&1 | tail -30")
    log += sh(f"python scripts/time_gpu.py --root /photos --threads 8 --pairs {pairs} --out /tmp/t.json")
    if accuracy:
        log += sh(f"python scripts/check_gpu_accuracy.py --root /photos --device cuda --pairs {accuracy} --out /tmp/a.json | tail -5")
    read = lambda p: Path(p).read_text() if Path(p).exists() else None
    return gpu, log, read("/tmp/t.json"), read("/tmp/a.json")


@app.local_entrypoint()
def main(gpus: str = "T4,A10,A100", quick: bool = False):
    calls = [job.with_options(gpu=g).spawn(g, 4 if quick else 20, 200 if g == "A10" and not quick else 0) for g in gpus.split(",")]
    for c in calls:
        gpu, log, timing, accuracy = c.get()
        print(f"===== {gpu}\n{log}")
        if quick:
            continue
        for name, text in ((f"gpu_timing_{gpu.lower()}", timing), ("gpu_accuracy_cuda", accuracy)):
            if text:
                (REPO / "results" / f"{name}.json").write_text(text)
