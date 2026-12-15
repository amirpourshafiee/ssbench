# ssbench: what actually improves on SIFT (Scale-Invariant Feature Transform)?

A small, tested benchmark that swaps one stage of the classic pipeline at a time:

| stage | classic | alternatives implemented here |
|---|---|---|
| detector + descriptor | SIFT (Difference of Gaussians, 128-d gradient histogram) | RootSIFT, DISK, ALIKED, KeyNet+AffNet+HardNet (affine covariant), DeDoDe (decoupled detector and descriptor) |
| matcher | Lowe ratio test + mutual nearest neighbour | LightGlue (learned, attention based) |
| verification | RANSAC (Random Sample Consensus) | MAGSAC++ (Marginalizing Sample Consensus) |

Not implemented, and why: training a new detector or descriptor (needs a GPU and days on MegaDepth), per-keypoint
uncertainty or reliability heads (same), and our own affine shape estimator (KeyNet+AffNet+HardNet is the pretrained stand-in).
All learned models are pretrained weights from kornia.

## Results

### MegaDepth-1500, real wide-baseline pairs (150 of the 1500 pairs, long side 1024 px, 2048 keypoints, MAGSAC++)

Pose error AUC (Area Under the Curve) at 5, 10 and 20 degrees, in percent. Each row uses its best inlier threshold
from {0.5, 1, 2, 3} px, picked on the same test pairs for every row alike. Interval is a 95% bootstrap over pairs.

| config | threshold | AUC@5 [95% CI] | AUC@10 | AUC@20 | matches |
|---|---|---|---|---|---|
| aliked+lightglue | 1.0 px | 61.7 [56.2-67.2] | 76.2 | 85.9 | 667 |
| disk+lightglue | 0.5 px | 62.2 [56.5-67.6] | 75.2 | 84.1 | 892 |
| rootsift+lightglue | 0.5 px | 59.0 [53.8-64.2] | 74.0 | 83.6 | 355 |
| aliked+ratio0.9 | 0.5 px | 53.5 [47.4-59.1] | 69.2 | 79.3 | 511 |
| aliked+ratio0.8 | 0.5 px | 48.7 [42.6-54.1] | 64.4 | 76.2 | 381 |
| disk+ratio0.9 | 0.5 px | 45.4 [39.7-50.5] | 60.4 | 71.9 | 605 |
| disk+ratio0.8 | 0.5 px | 46.9 [41.1-52.8] | 59.0 | 67.8 | 429 |
| rootsift+ratio0.8 | 0.5 px | 38.3 [32.7-43.6] | 55.0 | 69.7 | 182 |
| sift+ratio0.8 | 0.5 px | 37.6 [31.5-43.6] | 54.0 | 68.5 | 184 |
| rootsift+ratio0.9 | 0.5 px | 34.4 [28.5-40.6] | 48.3 | 61.7 | 320 |
| sift+ratio0.9 | 0.5 px | 26.8 [21.4-32.5] | 40.5 | 54.2 | 321 |


Paired bootstrap differences in AUC@5 (same 150 pairs, so tighter than the intervals above suggest):

| comparison | difference | 95% interval |
|---|---|---|
| RootSIFT: LightGlue vs ratio test | +20.7 | +14.5 to +27.0 |
| ratio test: ALIKED vs RootSIFT | +15.1 | +9.3 to +21.4 |
| ratio test: DISK vs RootSIFT | +8.6 | +2.6 to +14.8 |
| ALIKED: LightGlue vs ratio test | +8.2 | +3.3 to +13.3 |
| DISK: LightGlue vs ratio test | +15.2 | +9.9 to +20.8 |
| with LightGlue: ALIKED vs RootSIFT | +2.7 | -2.6 to +8.0 (not distinguishable) |
| with LightGlue: DISK vs RootSIFT | +3.2 | -2.5 to +8.7 (not distinguishable) |
| ratio test: RootSIFT vs SIFT | +0.7 | -5.1 to +6.0 (not distinguishable) |

RANSAC vs MAGSAC++ (OpenCV `RANSAC` vs `USAC_MAGSAC`, best threshold each): RootSIFT+ratio 38.2 vs 38.3, RootSIFT+LightGlue 54.0 vs 59.0,
ALIKED+LightGlue 45.8 vs 61.7, DISK+LightGlue 37.1 vs 62.2. With dense learned matches OpenCV's plain RANSAC lost a lot here.
I did not investigate why (iteration cap, threshold range and keypoint localization noise are all candidates).

### Synthetic invariance test (exact ground-truth homographies, 120 pairs, 300 to 512 px images)

Share of pairs with mean corner error <= 5 px (MAGSAC++, 3 px threshold). Both images of a pair come from one photo, so
this tests invariances, not real-world robustness.

| config | overall | scale 2-4x | rotation | viewpoint | illumination |
|---|---|---|---|---|---|
| RootSIFT + ratio 0.9 | 95 | 87 | 100 | 100 | 93 |
| SIFT + ratio 0.8 | 93 | 80 | 100 | 100 | 93 |
| RootSIFT + LightGlue | 92 | 73 | 100 | 100 | 97 |
| ALIKED + LightGlue | 75 | 57 | 47 | 100 | 97 |
| DISK + LightGlue | 72 | 60 | 30 | 100 | 97 |
| DISK + ratio 0.9 | 58 | 33 | 7 | 100 | 93 |

On a 60-pair subset: KeyNet+AffNet+HardNet + ratio 0.9 scores 87 (rotation 100, scale 53), DeDoDe + ratio 0.9 scores 47.
DeDoDe was run with the upright weights and the ratio test rather than its own matcher, so treat that row as a weak lower bound.
Enlarging images 2x (learned models were trained on larger images) changed little: ALIKED+LightGlue 77 to 80, DISK+LightGlue 70 to 72.

Detector repeatability at 3 px: learned detectors win on viewpoint (78-80% vs 51%) and illumination (64-70% vs 38%).

## Reading the results

- On real pairs the matcher is the biggest lever, then the learned keypoints, and with LightGlue on top the keypoint choice is not statistically separable on 150 pairs.
- On rotation the learned upright models fail (DISK 7-30%), SIFT is exact. Scale of 2-4x also favours SIFT.
- RootSIFT over SIFT and the choice of detector under LightGlue are within noise here. Do not claim them as wins.

## Limits (read before quoting any number)

- 150 of 1500 MegaDepth pairs, 1024 px and 2048 keypoints on CPU. Published numbers use all pairs, usually 1600 px, and different estimators, so they are not comparable.
- Inlier threshold and ratio were tuned on the test pairs for every method alike. Several best thresholds sit at the 0.5 px edge of the sweep, so the true optimum may be lower.
- Synthetic pairs: 30 per category, wide intervals, single-photo pairs.
- LightGlue runs with pruning off. Pretrained weights come from kornia and were trained on other data than SIFT-era baselines saw.

## Reproduce

```
pip install opencv-python-headless torch kornia scikit-image pytest
PYTHONPATH=src python -m pytest -q                         # 54 tests, 7 of them load pretrained models
PYTHONPATH=src python -m ssbench.bench_synth --extractors sift rootsift disk aliked --per-source 6 --out results/synth_main.json
PYTHONPATH=src python -m ssbench.bench_megadepth --root <megadepth1500 dir> --n-pairs 150 --out results/md1500.json
```
