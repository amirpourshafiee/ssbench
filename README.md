# DASH: fast image matching without a neural network

[![tests](https://github.com/amirpourshafiee/dashcv/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/amirpourshafiee/dashcv/actions/workflows/tests.yml)

DASH finds the same points in two photos. It runs on a CPU in C++, or on a GPU (graphics processing unit), and needs nothing but NumPy.

```bash
pip install git+https://github.com/amirpourshafiee/dashcv
```

```python
from dashcv import DashPairMatcher

points_a, points_b, info = DashPairMatcher(consistent=True).match(photo_a, photo_b)   # grayscale uint8 arrays; any in-plane rotation
```

- **Options:** `views=True` handles strong changes of viewpoint, for 2 to 2.5 times the time. `match(..., angle=0)` is for photos that are both upright. `backend="gpu"` runs on an
  NVIDIA or Apple GPU and needs PyTorch: `pip install "dashcv[gpu] @ git+https://github.com/amirpourshafiee/dashcv"`.
- **More accurate, slower:** `DashPairMatcher(16384, saddles=True, grow=True)` finds more matches and places them more exactly, for about 2.3 times the time. It helps most on small photos (about 900 px), and only when
  PoseLib, not OpenCV's MAGSAC++, estimates the pose. Adding `views=True` gives the best accuracy, at about 5 times the time. See round seventeen in [`docs/experiments.md`](docs/experiments.md).
- **Faster:** `DashPairMatcher(consistent=True, fast=True)` takes about 20 to 30% less time on a CPU (Intel or Apple), and 30 to 45% less on processors without 8-bit dot products.
  On four test sets accuracy changed by -0.4 to +0.8 points of AUC@5, with no consistent loss. A small loss on landmark photos is not excluded, so it is off by default. See round nineteen.
- **Requirements:** Linux or macOS, Python 3.10 or newer, and a C++17 compiler (macOS: `xcode-select --install`; Debian or Ubuntu: `apt install g++`).
  Without a compiler, or on Windows (not tested there), set `DASHCV_NATIVE=0` before installing. That gives the Python version, about 12 times slower.
- **Accuracy and speed:** on 17 unseen ETH3D scenes it is about level with ALIKED + LightGlue at a small fraction of the CPU time, and well ahead of SIFT. It is not better everywhere: see
  the results below, and the limits in [`docs/experiments.md`](docs/experiments.md).

`dash` is another project on the Python package index, hence the name `dashcv`.

## What the matches look like

The same photo pair in every row. Blue: correct. Orange: wrong. Click a picture to enlarge it.

| Brick yard | Burnt warehouse | Old hall | Abandoned bakery |
|---|---|---|---|
| [![Matches of five methods in a brick yard](docs/images/matches/brick_yard.jpg)](docs/images/matches/brick_yard.jpg) | [![Matches of five methods in a burnt warehouse](docs/images/matches/burnt_warehouse.jpg)](docs/images/matches/burnt_warehouse.jpg) | [![Matches of five methods in an old hall](docs/images/matches/old_hall.jpg)](docs/images/matches/old_hall.jpg) | [![Matches of five methods in an abandoned bakery](docs/images/matches/abandoned_bakery.jpg)](docs/images/matches/abandoned_bakery.jpg) |

| correct / all matches | Brick yard | Burnt warehouse | Old hall | Abandoned bakery |
|---|---|---|---|---|
| DASH | 72 / 83 | 81 / 83 | 395 / 422 | 446 / 450 |
| ALIKED + LightGlue | 32 / 47 | 169 / 210 | 266 / 289 | 192 / 218 |
| XFeat + LighterGlue | 88 / 152 | 258 / 362 | 414 / 584 | 38 / 117 |
| SIFT, ratio test | 2 / 45 | 53 / 92 | 203 / 289 | 185 / 211 |
| ORB, ratio test | 1 / 96 | 17 / 115 | 72 / 203 | 69 / 176 |

**These four pairs are illustrations, not a benchmark, and they flatter DASH.** On the 1462 ETH3D test pairs, ALIKED + LightGlue is slightly ahead of this version of DASH (86.2 against 84.9 AUC@5, the area
under the pose-error curve up to 5 degrees). In the brick yard ALIKED's camera pose is also closer (3.6 degrees off, DASH 7.7), though from fewer correct matches.

- **Pairs:** the places were picked by eye; a fixed rule took one pair from each before any method ran.
- **Correct** means within 3 px of the line predicted by the camera positions, which COLMAP worked out from all photos of the place, using SIFT features. A wrong match along that line passes, which is likeliest on
  repeated bricks.
- **Settings:** plain DASH with 8192 keypoints; the others as chosen for ETH3D.
- **Photos:** [Poly Haven](https://polyhaven.com), CC0, so the pictures are free to reuse. Made by `scripts/match_figures.py`.

# The benchmark behind it: what actually improves on SIFT?

DASH came out of this benchmark, which is the rest of this repository. Its code is in `src/ssbench` and needs a clone, not the pip package.

A tested benchmark of SIFT (Scale-Invariant Feature Transform) against learned local features (ALIKED, DISK, LightGlue) for
two-view pose estimation on MegaDepth-1500, followed by nine rounds of experiments on rotation, scale robustness and speed, run on a
2-core CPU. Negative results are reported with the same care as positive ones.

## Results in one page

**1. On ordinary photo pairs, the learned stack wins by a wide margin.** On all 1500 MegaDepth-1500 pairs, ALIKED + LightGlue +
MAGSAC++ scores 63.5 pose AUC@5 (area under the pose-error curve up to 5 degrees) against 36.5 for SIFT with the ratio test:
**+27.0 points, 95% interval +24.9 to +29.1.**

**2. Learned features are not rotation invariant, and a rotation search fixes most of it.** With the second image rotated at random,
stock ALIKED collapses to 14.7. Describing the second image at four 90-degree turns and keeping the best brings it back to 46.3.

![Rotated real photos](results/figures/final_rotated_auc5.png)

**3. The best system found:** the ALIKED authors' rotation-trained detector, a descriptor fine-tuned here on that frozen detector (v3),
a 2-pass rotation choice made with a linear steerer (steer2), and LightGlue. It scores 53.8 on the rotated pairs, about twice SIFT's 27.9.
It costs half the network passes of the full 4-way search, with no measurable loss in accuracy.

![Paired differences](results/figures/final_paired_differences.png)

Each row is a paired comparison on the same 60 fresh pairs. Filled points have intervals that exclude zero. The v3 descriptor is the
best point estimate, but it is **not** separable from the authors' own weights (+2.8, interval -4.9 to +10.2).

**4. SIFT still wins on large zoom.** On synthetic pairs zoomed 2x to 4x, SIFT succeeds on 88% and the best learned configuration on 68%.
The failures are large zoom-ins, where the zoomed image has little detail left.

![Large zoom](results/figures/final_scale.png)

**5. DASH: a fast CPU feature that beats plain ALIKED. At its slowest setting it is about level with ALIKED + LightGlue.**
**On unseen photos** (Image Matching Challenge 2021, rules fixed beforehand, round fifteen) DASH scores 62.5 AUC@5 on nine landmarks: 4.7 behind ALIKED + LightGlue at about a tenth of the CPU time,
2.7 ahead of plain ALIKED, 2.9 ahead of XFeat with LighterGlue. With viewpoint correction (`views=True`, about 2.5 times slower, second look) it reaches 66.0, with twice the keypoints as well 67.6, and with saddle points and match growing on top 68.7
(third look, round seventeen; 1.2 s per pair on 2 cores). That is 1.5 [+0.7, +2.4] ahead of ALIKED + LightGlue over pairs, though not surely for other landmarks (-0.8 to +4.1 over whole scenes); on the challenge's park videos and on MegaDepth-1500 the two
cannot be told apart. On 17 ETH3D scenes (round sixteen), viewpoint correction with 16384 keypoints scores 89.4 against 86.2 for ALIKED + LightGlue with 2048 keypoints, at about a seventeenth of the CPU time; given 4096 or 8192 keypoints, ALIKED + LightGlue draws level (88.5 and 89.4).
**On a GPU most of the speed lead is gone** (round eighteen): at equal accuracy (89.5 and 89.4) DASH takes 142 ms against 334 on a T4, 81 against 134 on an A10, but 87 against 67 on an A100.
All this is for poses from PoseLib: with OpenCV's MAGSAC++, match growing does not help and ALIKED + LightGlue stays ahead on MegaDepth-1500 (63.1 against 60.3). The numbers below come from sets that partly informed its design and are more favourable. DASH is a C++ feature added in rounds seven to ten.
For upright photos with 8192 keypoints it scores 57.8 AUC@5 on MegaDepth-1500, against 54.7 for ALIKED at its best setting (+3.1 [+2.2, +4.2]). On ScanNet-1500,
used for no choice, it scores 13.9 against 12.0 (+1.9 [+1.1, +2.8]). These are means over 5 match orders, which matter: one order moves a score by up to
about 1 point. At an equal 2048 keypoints on MegaDepth the two are level. A pair takes 0.2 s on 2 cores, against 5 s.
A local consistency filter (AdaLAM, Adaptive Locally-Affine Matching, no learned weights) lifts DASH to 60.9 (+2.8 [+2.0, +3.7]) for about 15 ms more,
and does nothing for ALIKED on MegaDepth and harm on ScanNet, so the lead over ALIKED's best setting becomes +6.1 [+4.9, +7.2] on MegaDepth and +2.7 [+1.7, +3.6] on ScanNet.
All of these use OpenCV's MAGSAC++ at 0.25 px. **With each method at its best pose estimator (round thirteen)**, DASH scores 65.4 on MegaDepth: level with ALIKED + LightGlue (65.8, with a quarter of the keypoints and about 26 times the CPU time),
4.9 ahead of plain ALIKED, and 6.3 ahead of the best XFeat variant. Indoors, on ScanNet, DASH (16.1) only equals sparse XFeat and is behind XFeat with LighterGlue (20.0).
LightGlue trained on DASH descriptors did not help outdoors (rounds eleven and twelve). For photos turned by any angle, `DashPairMatcher` finds
one rotation per pair and scores the same as on upright photos (58.4, all 1500 pairs; 60.5 with the filter, `consistent=True`).

## What did not work (details in the experiment log)

| attempt | result on fresh real pairs |
|---|---|
| fine-tuning the full ALIKED model for rotation (v1, v2) | below the authors' weights; diagnostics show the detector lost rotation repeatability |
| replacing the 4x search by a linear steerer alone | 9 to 22 AUC@5 points worse than the search |
| image-pyramid detection | helps the ratio test on zoom, nothing with LightGlue, still far behind SIFT |
| "Ziggurat": classical techniques (from SIFT and ORB) on the learned score map (rotation pooling, scale-space extrema, sub-pixel fit, edge rejection, ANMS) | better repeatability, 5 to 7 points lower pose accuracy |
| post-match sub-pixel refinement by patch correlation | +5 to +10 on development pairs, nothing on fresh pairs |

## Quick start

```bash
pip install -r requirements.txt          # tested on Python 3.13; a CPU is enough
PYTHONPATH=src python examples/match_two_images.py photo0.jpg photo1.jpg --out matches.jpg
```

```python
from ssbench.features import load_image
from ssbench.pipeline import RotationRobustMatcher

img0, _ = load_image("photo0.jpg", 640)
img1, _ = load_image("photo1.jpg", 640)
k0, k1, info = RotationRobustMatcher().match(img0, img1)   # matched pixels in each image; any in-plane rotation
print(info)  # chosen rotation, match count
```

### DASH from a clone

```python
import cv2
from dashcv import DashPairMatcher   # first: pip install pybind11 && bash scripts/build_native.sh

k0, k1, info = DashPairMatcher().match(cv2.imread("photo0.jpg", 0), cv2.imread("photo1.jpg", 0))
```

The same matcher runs on a GPU (graphics processing unit) with `DashPairMatcher(backend="gpu")`, with the same accuracy. Per pair at 8192 keypoints, against C++ on
8 threads: NVIDIA A100 18 ms against 85, A10 17 against 69, T4 36 against 96, Apple M1 78 against 88. See "DASH on a GPU" in `docs/experiments.md`.

`RotationRobustMatcher(steer=False)` uses the full 4-way rotation search instead of steer2.

## How it was evaluated

- **Two-view pose on MegaDepth-1500** (the SuperGlue/LoFTR protocol): relative pose from an essential matrix with MAGSAC++; AUC of the
  pose error at 5, 10 and 20 degrees.
- **Rotation experiments:** the second image of each pair is rotated by a random angle in [-180, 180] degrees, and poses are scored in
  the unrotated frame.
- **Development pairs and fresh pairs:** settings were chosen on 60 development pairs. Each final claim was then made on 60 fresh pairs
  that share none of them, with the MAGSAC++ pixel threshold (0.25 px) fixed on the development pairs. When the development and fresh
  results disagreed (round six), the fresh result is the one reported.
- **Paired bootstrap** over pairs (2000 resamples) for every difference. "Separable" means the 95% interval excludes zero.
- **Synthetic pairs** with exact homographies for scale, rotation, viewpoint and illumination, and diagnostic sweeps of detector
  repeatability and descriptor accuracy at ground-truth points.

## Limits

- The rotated real-photo evidence is 60 + 60 pairs from two MegaDepth scenes. Differences under about 8 AUC points are not separable at this size.
- Each fine-tune was trained once, on 2,600 COCO images, on a CPU. LightGlue was not retrained for the fine-tuned descriptor.
- The synthetic tests are warps of a few source photos: useful for mechanisms, not a substitute for real data.
- `scripts/run_on_mac.sh` has never been run on a Mac.

## Repository

| path | contents |
|---|---|
| `src/ssbench/pipeline.py` | the best pipeline as one class |
| `src/ssbench/bench_megadepth.py`, `bench_rotated.py`, `bench_synth.py` | the benchmarks |
| `src/ssbench/finetune.py`, `steerer.py`, `detector.py`, `refine.py`, `diagnose.py` | the experiments |
| `src/dashcv/` | the DASH feature and `DashPairMatcher` |
| `src/dashcv/gpu.py`, `kernels.py`, `dash.metal`, `cuda.py`, `scripts/time_gpu.py`, `scripts/check_gpu_accuracy.py`, `scripts/modal_gpu.py` | DASH on an NVIDIA or Apple GPU, its timing, and its accuracy against the C++ version |
| `src/dashcv/views.py`, `grow.py`, `native/grow.cpp`, `bench_views.py`, `bench_grow.py`, `scripts/report_grow.sh`, `scripts/time_grow.py` | viewpoint correction and match growing, their benchmarks, report and timing |
| `src/dashcv/adalam.py`, `bench_adalam.py` | the AdaLAM match filter for any feature, and its benchmark |
| `src/ssbench/lg_train.py`, `bench_lightglue_dash.py`, `scripts/modal_lightglue.py` | training LightGlue on DASH descriptors, its test, and the job for a rented GPU |
| `src/ssbench/imc.py`, `docs/imc_protocol.md`, `scripts/run_imc.sh` | the test on unseen photos and the rules fixed before it |
| `src/ssbench/eth3d.py`, `docs/eth3d_protocol.md`, `scripts/run_eth3d.py`, `scripts/report_eth3d.py` | the second test on unseen photos, with ORB, DSP-SIFT and the contribution of each part |
| `src/ssbench/xfeat.py`, `bench_xfeat.py` | XFeat through the authors' code, and its comparison with DASH under two pose estimators |
| `native/`, `scripts/build_native.sh` | optional C++ core for DASH and the slow numeric loops (needs a C++17 compiler and pybind11). Without it, everything runs in Python |
| `checkpoints/` | fine-tuned weights (v1 to v3) and fitted steerers |
| `results/` | raw per-pair results (JSON), reports and figures |
| `docs/experiments.md` | **the full experiment log**: all nineteen rounds, every table, and the commands that reproduce them |
| `docs/writeup.md` | a short narrative write-up |

Tests: `PYTHONPATH=src:tests python -m pytest -q`. GitHub runs them on Linux x86, Linux ARM and an Apple silicon Mac for every pull request, with and without the C++ core (`.github/workflows/tests.yml`), and builds and checks the pip packages when their contents change (`packages.yml`). Releases to PyPI: [`docs/releasing.md`](docs/releasing.md). Figures: `PYTHONPATH=src python -m ssbench.figures final --md <results> --synth <results>`
(the exact command is in the experiment log).

## License and credits

Code: MIT (`LICENSE`). The checkpoints are derived from ALIKED (BSD-3-Clause). LightGlue, DISK and kornia are Apache-2.0. Data
(MegaDepth, COCO) is not included. See `NOTICE.md` for details. ALIKED is by Zhao et al.; LightGlue by Lindenberger, Sarlin and Pollefeys;
the steerer idea by Bökman et al.
