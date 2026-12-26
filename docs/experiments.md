# ssbench experiment log: nine rounds, with every table

This is the full record behind the [front-page README](../README.md): methods, every result table, failed attempts, and the commands that reproduce them. Paths are relative to the repository root unless they are links.

> **Summary (read this first).**
> - Swapping SIFT for a learned stack on real wide-baseline pairs is a large, clear gain: on all 1500 MegaDepth-1500 pairs, ALIKED + LightGlue + MAGSAC++ scores 63.5 AUC (area under the curve of the pose error up to 5 degrees, "AUC@5") against 36.5 for SIFT + ratio test (+27.0 points, 95% interval +24.9 to +29.1).
> - Learned features are not rotation invariant. On a randomly rotated second image they collapse (stock ALIKED + LightGlue: 14.7 AUC@5 on 60 fresh pairs) until a test-time rotation search is added (46.3). With the search they beat SIFT (27.9) by about 17 to 24 points with LightGlue; with the plain ratio-test matcher the margin is smaller and for some models not separable.
> - SIFT is still better on large zoom-in (synthetic scale category: SIFT 88%, best learned 65 to 68%), probably because the zoomed-in image has too little detail left for the learned models to match (an information limit more than a tolerance limit).
> - I fine-tuned ALIKED for rotation and scale twice on a CPU. Neither fine-tune beat the authors' own rotation-trained weights, and the second is no better than stock ALIKED plus the search. The best system found is the authors' rotation weights + rotation search + LightGlue. This is a benchmark and a negative result, not a new method.
> - Diagnostics show why the fine-tunes failed: they improved the descriptor but made the detector much less rotation repeatable. The authors' detector with my descriptor ties the authors' model on real photos. A linear steerer (one network pass instead of four) is 4x faster but costs 9 to 22 AUC@5 points on real photos.
> - Round four: training only the descriptor on the authors' frozen detector (v3) gives the best rotated real-photo score so far (54.4 AUC@5 vs 51.6), though within noise of the authors' model. Choosing the rotation with the steerer and then describing once more (steer2) matches the 4x search with LightGlue at half the network passes. An image pyramid fixes scale for the ratio-test matcher but not against SIFT.
> - Round five: a training-free detector adding classical techniques from SIFT and ORB (rotation pooling, scale-space extrema, sub-pixel, edge rejection, ANMS) to the aliked-n16rot score map improves repeatability but lowers real-photo pose accuracy by 5 to 7 AUC@5 points, not separable. The stock detector stays.
> - Round six: refining matched keypoints by patch correlation after matching looked promising on development pairs (+4.6 and +9.9) but did nothing on fresh pairs (-3.7 to +1.7, none separable).
> - Caveats: the rotated real-photo evidence is 60 + 60 pairs from two MegaDepth scenes with one run per model; the Mac script was never run on a Mac; the sections below say what each number does and does not show.

### The rotation results in three pictures

![Rotated real photos](../results/figures/rotated_fresh_auc5.png)

Real photos with a randomly rotated second image (60 fresh MegaDepth pairs, LightGlue matcher). Without a rotation search a learned model is worse than SIFT; with it, every learned model is ahead of SIFT, and the authors' rotation weights are the best. My two fine-tunes are level with stock ALIKED.

![Threshold sensitivity](../results/figures/threshold_sensitivity.png)

The pixel threshold of the robust estimator matters a lot for SIFT and for the plain ratio test, and little for LightGlue. This is why every row uses one shared threshold chosen on other pairs.

![Synthetic pairs by category](../results/figures/synthetic_by_category.png)

Synthetic pairs with exact ground truth. Rotation is solved for everyone once the search is on. SIFT is clearly ahead on scale.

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

### MegaDepth-1500, full run (all 1500 pairs, long side 1600 px, 2048 keypoints, MAGSAC++)

Pose error AUC (Area Under the Curve) at 5, 10 and 20 degrees, in percent, SuperGlue/LoFTR protocol. The inlier threshold is
chosen **out of sample**: pairs are split into two interleaved halves, the threshold is tuned on one half and scored on the
other, and the two halves are put back together. Swept: MAGSAC++ {0.25, 0.5, 1, 2} px. Interval is a 95% bootstrap over pairs.
Raw errors: `results/md1500_full_1600.json`, tables: `results/md1500_full_1600_report.md`.

| config | AUC@5 [95% CI] | AUC@10 | AUC@20 | threshold chosen (px) | pairs with no pose | matches per pair |
|---|---|---|---|---|---|---|
| ALIKED + LightGlue | 63.5 [61.6-65.2] | 76.4 | 85.5 | 0.5 / 0.25 | 1.5% | 715 |
| DISK + LightGlue | 58.3 [56.5-60.1] | 72.0 | 82.1 | 0.5 / 0.5 | 1.1% | 762 |
| RootSIFT + LightGlue | 55.9 [54.1-57.6] | 70.3 | 81.0 | 0.25 / 0.25 | 1.5% | 335 |
| ALIKED + ratio 0.9 | 54.6 [52.8-56.3] | 68.7 | 79.2 | 0.25 / 0.25 | 0.7% | 544 |
| DISK + ratio 0.8 | 47.4 [45.4-49.3] | 59.2 | 67.9 | 0.25 / 0.25 | 17.2% | 347 |
| RootSIFT + ratio 0.8 | 40.8 [39.0-42.6] | 55.4 | 68.0 | 0.25 / 0.25 | 0.8% | 178 |
| SIFT + ratio 0.8 | 36.5 [34.6-38.4] | 50.7 | 62.8 | 0.25 / 0.25 | 1.0% | 183 |

Paired bootstrap of AUC@5 differences (same 1500 pairs, 2000 resamples). Every difference below is statistically separable:

| comparison | difference | 95% interval |
|---|---|---|
| ALIKED+LightGlue vs plain SIFT+ratio | +27.0 | +24.9 to +29.1 |
| RootSIFT: LightGlue vs ratio test | +15.0 | +13.2 to +16.8 |
| ALIKED: LightGlue (0.9 ratio -> LightGlue) | +8.9 | +7.5 to +10.3 |
| ratio test: ALIKED vs RootSIFT | +13.8 | +11.7 to +15.9 |
| ratio test: DISK vs RootSIFT | +6.5 | +4.5 to +8.7 |
| with LightGlue: ALIKED vs RootSIFT | +7.6 | +5.9 to +9.3 |
| with LightGlue: DISK vs RootSIFT | +2.4 | +0.7 to +4.1 |
| with LightGlue: ALIKED vs DISK | +5.2 | +3.9 to +6.4 |
| ratio test: RootSIFT vs SIFT | +4.3 | +2.7 to +5.9 |

Checks that were run on this result:

- AUC code cross-checked against an independent exact step-function integral (`analysis.step_auc`): within 0.1 point on every row.
- Out-of-sample thresholds gave the same AUC@5 as picking the best threshold on all pairs (oracle) within 0.3 points, so threshold tuning did not inflate these rows.
- The best MAGSAC++ threshold sat at the 0.25 px edge of the sweep for most rows, so I extended it to 0.1 and 0.15 px on a random 500 pairs
  (`results/md1500_lowthr_report.md`): both are worse (for example ALIKED+LightGlue 61.5 and 62.2 vs 63.9 at 0.25 px). 0.25 px is an interior optimum.
- Scene split: scene 0015 (600 pairs) and scene 0022 (900 pairs) behave differently. ALIKED+LightGlue 74.7 vs 56.0, RootSIFT+LightGlue 58.3 vs 54.3.
  The learned features gain much more on 0015, so the ranking among LightGlue stacks depends on the scenes, and MegaDepth-1500 has only two.
- The earlier 150-pair, 1024 px run (below) was too optimistic for the learned stacks and too noisy to separate them. On the same 150 pairs at 1600 px
  ALIKED+LightGlue scores 66.2, against 63.5 on all 1500 (`results/md1500_subset_vs_full.md`).

OpenCV RANSAC vs MAGSAC++ on the full run (AUC@5, out-of-sample threshold): ALIKED+LightGlue 52.1 vs 63.5, RootSIFT+LightGlue 47.3 vs 55.9,
DISK+LightGlue 45.3 vs 58.3, RootSIFT+ratio 35.4 vs 40.8, SIFT+ratio 32.0 vs 36.5. MAGSAC++ is ahead on every row, by 9 to 13 points for the LightGlue stacks.
The cause was not investigated.

Not like-for-like with published leaderboard numbers (for example SuperPoint+SuperGlue at about 57.6 AUC@5 with LO-RANSAC): this uses
different keypoints, a different robust estimator, tuned thresholds and 2048 keypoints. Do not read it as "beats SuperGlue".

### Earlier subset run (150 of the 1500 pairs, long side 1024 px, 2048 keypoints, MAGSAC++), superseded by the full run above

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

## Rotation robustness: a small fine-tuning attempt, and what actually works

Question: can a learned detector and descriptor be made rotation robust enough to beat SIFT on rotated photos? Short answer: yes, but the
gain comes from a test-time rotation search plus the authors' own rotation-trained weights. My first fine-tune (v1) did not improve on them. A second, wider-scale
fine-tune (v2, next section) is no better than stock ALIKED plus the search and is probably worse than the authors' weights. Both fine-tunes are small CPU-only runs.

**Where the stock models break.** Correct matches per pair on 16 held-out COCO crops per angle (scale 1, mutual nearest neighbour plus ratio 0.9, 3 px):

| relative rotation | 0 | 10 | 20 | 30 | 40 | 50 | 60 | 90 | 135 | 180 |
|---|---|---|---|---|---|---|---|---|---|---|
| aliked-n16 (upright weights) | 177 | 156 | 110 | 40 | 2 | 0 | 0 | 0 | 0 | 0 |
| aliked-n16rot (authors' rotation-augmented weights) | 125 | 121 | 88 | 77 | 56 | 33 | 7 | 0 | 0 | 0 |

So upright ALIKED tolerates about 25 degrees, the rotation weights about 50, nothing beyond 60. SIFT is invariant by construction.

**Method (finetune.py).** Equivariance distillation. A frozen upright teacher (aliked-n16) describes image A. The student (initialised from aliked-n16rot) sees B, which is A under a
known random similarity (rotation uniform in +-55 degrees, scale 0.75 to 1.33, mild perspective) with independent photometric changes. Losses: InfoNCE (temperature 0.1) plus cosine between
student descriptors on B and teacher descriptors on A at corresponding points; peak-weighted squared error between the student score map on B and the teacher score map warped to B; an anchor that keeps
the student equal to the teacher on upright images. BatchNorm statistics frozen, 0.68 M parameters, AdamW lr 5e-5 with cosine decay, 1200 steps of 4 pairs of 256 x 256 crops from 2,500 COCO images
(about 39 minutes on 2 CPU cores). The 100 last images (sorted by name) are held out for validation; MegaDepth-1500 and the synthetic test sources were never used for training.
Full-circle coverage is not learned: it comes from rotation_tta.py, which describes the second image at 0, 90, 180 and 270 degrees on top of its own rotation and keeps the variant with the most matches (residual rotation at most 45 degrees; rotating by 90 degrees is lossless).

**Two failed attempts first** (kept in the history because they explain the final design):
1. Full 360 degree rotation plus 3x scale in 2,400 steps. After 300 steps validation matches had dropped (41 to 14 per pair on near-upright pairs) with no gain on rotated pairs. Stopped. The task was too hard for this budget and I had not measured where the stock models break (table above).
2. Narrower task, but with an L1 score-map loss against a sparse target. The loss was minimised by shrinking the whole map, peaks fell under the detector threshold and keypoints vanished (676, 20, 3, 38, 25, 14 on six test images against 142, 239, 114, 502, 249, 213 for the original). Fixed with a peak-weighted squared error, regression test `test_score_loss_punishes_a_collapsed_map...`, and keypoint counts in every validation line.

**Held-out validation (in distribution: same synthetic warps and photometry as training; 48 pairs from the 100 held-out images).** Correct matches per pair by relative rotation:

| model | 0-15 | 15-30 | 30-45 | 45+ | keypoints per image |
|---|---|---|---|---|---|
| aliked-n16 (teacher) | 126 | 69 | 5 | 0 | 163 |
| aliked-n16rot (initialisation) | 100 | 78 | 45 | 16 | 130 |
| fine-tuned (1200 steps) | 162 | 123 | 64 | 26 | 209 |

Read this with care: the fine-tuned model also detects more keypoints (209 vs 163), which inflates the match counts, and this is the distribution it was trained on. It does not predict the real-photo result below.

**MegaDepth-1500 with a randomly rotated second image, development pairs** (`bench_rotated.py megadepth`, seed 0; 60 pairs, long side 640 px, 1024 keypoints, MAGSAC++; the second image is rotated by a random angle in [-180, 180], poses are scored in the unrotated frame; SIFT gets the same rotated image).
AUC in %. **One MAGSAC++ inlier threshold is used for every row**: 0.25 px, the value that maximises the mean AUC@5 over all rows on these development pairs (grid 0.125, 0.25, 0.5, 1, 2). It is applied unchanged to the fresh pairs in round two.
The ratio-test rows and SIFT depend strongly on that threshold (SIFT AUC@5 at 0.125 / 0.25 / 0.5 / 1 / 2 px: 26.7 / 29.0 / 21.5 / 13.5 / 6.4); LightGlue rows move by a few points. The full sweep is in `results/rot_md_dev_report.md`.
An earlier version of this README tuned the threshold per row on a grid that stopped at 0.5 px. That understated SIFT (21.5 instead of 29.0) and every ratio-test row, and it made my v1 fine-tune look better against SIFT than it is. The tables below replace it.

| config | AUC@5 [95% CI] | AUC@10 | AUC@20 | rotation picked right |
|---|---|---|---|---|
| SIFT + ratio 0.8 | 29.0 [20.1-38.8] | 43.0 | 56.9 | |
| ALIKED + LightGlue, upright pair (reference) | 58.1 [49.8-66.0] | 74.7 | 86.7 | |
| ALIKED + LightGlue, rotated, no search | 10.9 [4.9-17.8] | 13.7 | 15.9 | |
| ALIKED + LightGlue, rotated, rotation search | 46.9 [38.4-55.7] | 62.2 | 77.0 | 97% |
| aliked_rot (authors' weights) + LightGlue, upright pair | 54.8 [45.0-63.9] | 68.3 | 80.0 | |
| aliked_rot + LightGlue, rotated, rotation search | **52.5** [42.8-61.4] | 67.4 | 79.1 | 87% |
| fine-tuned v1 + LightGlue, upright pair | 58.6 [49.0-66.9] | 73.1 | 84.3 | |
| fine-tuned v1 + LightGlue, rotated, no search | 10.0 [4.1-16.7] | 14.6 | 20.5 | |
| fine-tuned v1 + LightGlue, rotated, rotation search | 39.5 [29.9-49.9] | 55.7 | 71.1 | 82% |
| ALIKED + ratio 0.9, rotated, rotation search | 35.0 [26.3-43.6] | 48.7 | 61.2 | 100% |
| aliked_rot + ratio 0.9, rotated, rotation search | 46.3 [36.7-55.7] | 61.7 | 74.4 | 95% |
| fine-tuned v1 + ratio 0.9, rotated, rotation search | 32.3 [23.6-41.1] | 49.8 | 65.8 | 98% |

Paired bootstrap differences in AUC@5 (points, 95% interval, same 60 pairs, 2000 resamples; produced by `--compare`):

| comparison | difference |
|---|---|
| aliked_rot + LightGlue + search vs SIFT | +23.5 [+13.2, +33.4] |
| aliked_rot + ratio + search vs SIFT | +17.3 [+8.1, +26.3] |
| stock ALIKED + LightGlue + search vs SIFT | +17.9 [+7.6, +28.2] |
| stock ALIKED + ratio + search vs SIFT | +6.0 [-3.5, +15.4] (not separable) |
| v1 + LightGlue + search vs SIFT | +10.5 [+0.4, +20.4] (barely separable) |
| v1 + ratio + search vs SIFT | +3.3 [-7.5, +13.0] (not separable) |
| v1 vs aliked_rot, both LightGlue + search | -13.0 [-20.1, -6.2] |
| v1 vs aliked_rot, both ratio + search | -14.0 [-22.3, -5.6] |
| v1 vs stock ALIKED, both LightGlue + search | -7.4 [-15.6, +0.2] (not separable) |
| v1 vs stock ALIKED, both ratio + search | -2.7 [-9.2, +3.7] (not separable) |
| stock ALIKED + LightGlue: search vs no search | +36.0 [+27.5, +45.2] |
| aliked_rot + LightGlue, search on a rotated pair vs the upright pair | -2.3 [-9.0, +3.7] (no detectable loss) |

**Synthetic homography pairs, rotated second image** (80 pairs, 20 per category, corner error up to 5 px, MAGSAC++):

| config | overall | scale | rotation | viewpoint | illumination |
|---|---|---|---|---|---|
| SIFT + ratio 0.8 | 92 | 80 | 100 | 100 | 90 |
| stock ALIKED + LightGlue + search | 89 | 60 | 100 | 100 | 95 |
| fine-tuned + LightGlue + search | 86 | 50 | 100 | 100 | 95 |
| aliked_rot + LightGlue + search | 84 | 35 | 100 | 100 | 100 |
| stock ALIKED + LightGlue, no search | 76 | 60 | 50 | 100 | 95 |
| fine-tuned + LightGlue, no search | 72 | 50 | 45 | 100 | 95 |

(Full table with ratio-test rows: `results/rot_synth_tta_report.md`.)

**What this says, frankly.**
- Beating SIFT on rotated real photos: yes for the authors' rotation weights (+23.5 AUC@5 points with LightGlue, +17.3 with the plain ratio test, both separable) and for stock ALIKED with LightGlue (+17.9). My v1 fine-tune only barely (+10.5, interval starting at +0.4; with the ratio test not separable).
- The rotation search is what delivers most of it. Stock upright ALIKED with LightGlue goes from 10.9 to 46.9 just by trying 4 rotations.
- My v1 fine-tune is not an improvement. It is 13 points worse than the authors' rotation weights it started from (separable) and 7 points worse than stock ALIKED plus search (interval just touching zero). Best explanation I can offer, untested: 1200 small steps on 256 px COCO crops with a narrow scale range pull the descriptors toward the training distribution while the real task (wide baseline, scale, viewpoint) needs more. I did not run the ablations that would settle it.
- On synthetic pairs SIFT still wins overall (92 vs 89 for the best learned). Rotation is no longer the gap (all search variants score 100%); scale of 2 to 4x is (SIFT 80, best learned 60, my v1 fine-tune 50, the rotation weights 35). My v1 training only covered scale 0.75 to 1.33 (v2 widens it; see round two).
- The best system found here is `aliked_rot` + rotation search + LightGlue: 52.5 on rotated pairs against 54.8 upright, no detectable loss. The cost is 4 extractions and 4 matcher calls for the second image.

**Limits of this section.** 60 MegaDepth pairs from the same two scenes, one seed for the rotation angles, one training run, no ablations. The fine-tuned descriptors are matched with LightGlue weights trained for the stock ALIKED descriptor, an approximation. LightGlue positions are given in the rotated canvas frame. Choosing the best rotation by match count is a heuristic (it picked the right 90 degree variant 82 to 100% of the time, depending on the model and matcher; at residuals near 45 degrees either neighbour is acceptable, so this is not an error rate).
Training data: 2,600 images from shard 0 of the `detection-datasets/coco` train split on Hugging Face (COCO images carry Creative Commons licences from Flickr; check them before redistributing the training images, which are not in this repository). Weights: `checkpoints/aliked_rot3.pt`, derived from ALIKED (BSD-3-Clause) via kornia weights. Load with `SSBENCH_CKPT_DIR=checkpoints` and extractor name `alikedft_aliked_rot3`.

## Round two: scale tolerance, a joint rotation and scale search, and a wider-scale fine-tune (v2)

The first section ended with scale (2 to 4x) as the remaining gap to SIFT, so round two attacks that. The search grid and the training mix were chosen after looking at the 60 development pairs (seed 0),
so the v2 numbers below come from **60 fresh MegaDepth pairs (seed 1) that share no pair with the development set**, evaluated at the pixel threshold that was fixed on the development pairs (0.25 px).

**Scale tolerance of the stock models** (correct matches per pair on 16 held-out COCO crops, rotation 0; precision omitted; counts are not comparable with the rotation table above, which used different matcher settings):

| scale of image B | 0.35 | 0.5 | 0.7 | 1.0 | 1.4 | 2.0 | 2.8 |
|---|---|---|---|---|---|---|---|
| aliked-n16 | 8.1 | 36.9 | 81.6 | 169.1 | 79.7 | 25.8 | 3.4 |
| aliked-n16rot | 1.2 | 18.6 | 56.9 | 125.7 | 54.1 | 12.6 | 0.7 |
| v1 fine-tune | 2.6 | 31.6 | 108.6 | 229.9 | 97.6 | 22.1 | 1.4 |

All of them tolerate roughly 0.7x to 1.4x and collapse beyond 2x. The v1 numbers are high partly because that model detects more keypoints.

**Joint rotation and scale search (`rotation_tta.search_pair`, mode `sim`).** The shrink factors 1, 0.71, 0.5, 0.35 and 0.25 are applied to either image. The second image is described at every scale and 4 rotations, the first image at every scale and no rotation.
Candidate pairs (36 in total): each of the 20 second-image variants against the unscaled first image, plus each of the 4 shrunk first images against the 4 rotations of the unscaled second image.
The candidate with the most ratio-0.9 matches is picked and only that pair goes to the final matcher (ratio test or LightGlue). Keypoints are mapped back to the original frame for pose and homography estimation.
On the seed-0 synthetic pairs it handled a zoomed-out B image (zoom 0.25 to 0.49) in every case I looked at, and zoom-in up to about 2.4x. It did not handle B zoomed in by more than about 2.5x for any learned model: the zoomed-in image is blurry, little detail is left, and the learned models get 9 to 48 correct matches
where SIFT gets 18 to 101. That is an information limit, not a tolerance limit, so more search cannot fix it.

**v2 fine-tune.** Same recipe, initialisation (aliked-n16rot) and teacher as v1, but the scale of image B is drawn log-uniformly from 0.5 to 2.0 with probability 0.6 (else 0.8 to 1.25), rotation +-55 degrees, 1200 steps (59 minutes on 2 CPU cores), seed 1.
Held-out in-distribution validation at the end: 99.5 correct matches per pair at precision 0.92 and 230 keypoints per image. By rotation bucket (0-15 / 15-30 / 30-45 / 45+): 124 / 131 / 61 / 47. These pairs include wide scale, so they are not comparable with the v1 validation table above.
Tolerance on held-out crops (correct matches per pair, 16 pairs each; precision in parentheses):

| relative rotation | 0 | 20 | 30 | 40 | 50 | 60 | 70 |
|---|---|---|---|---|---|---|---|
| aliked-n16rot | 126 (0.99) | 100 (0.97) | 95 (0.97) | 60 (0.95) | 34 (0.91) | 7 (0.62) | 2 (0.31) |
| v1 | 237 (0.99) | 185 (0.96) | 160 (0.94) | 111 (0.89) | 57 (0.82) | 8 (0.49) | 3 (0.28) |
| v2 | 240 (0.99) | 184 (0.96) | 155 (0.94) | 112 (0.89) | 56 (0.81) | 8 (0.46) | 2 (0.22) |

| scale of image B | 0.35 | 0.5 | 0.7 | 1.0 | 1.4 | 2.0 | 2.8 |
|---|---|---|---|---|---|---|---|
| aliked-n16rot | 1 (0.12) | 20 (0.81) | 64 (0.90) | 112 (0.99) | 56 (0.94) | 12 (0.66) | 0 (0.07) |
| v1 | 2 (0.28) | 34 (0.79) | 119 (0.93) | 228 (0.99) | 120 (0.96) | 19 (0.74) | 2 (0.21) |
| v2 | 9 (0.60) | 56 (0.88) | 126 (0.94) | 229 (0.99) | 124 (0.96) | 24 (0.78) | 3 (0.27) |

So v2 really did widen the scale tolerance at the zoomed-out side (0.5x: 56 vs 34 correct matches at higher precision), left rotation tolerance the same as v1, and left the zoom-in side (2x and up) nearly unchanged.
These are in-distribution numbers on COCO crops; they say what the training achieved, not what real photos do.

**Fresh synthetic pairs** (seed 1, 160 pairs, 40 per category, corner error up to 5 px, MAGSAC++; learned models run the joint rotation and scale search, SIFT runs plain because it is invariant by construction):

| config | overall [95% CI] | scale | rotation | viewpoint | illumination |
|---|---|---|---|---|---|
| SIFT + ratio 0.8 | **94** [91-98] | 88 | 100 | 100 | 90 |
| v2 + LightGlue + search | 89 [84-93] | 65 | 100 | 98 | 92 |
| v2 + ratio 0.9 + search | 89 [84-94] | 68 | 98 | 100 | 90 |
| aliked_rot + LightGlue + search | 86 [80-91] | 55 | 100 | 100 | 88 |
| aliked_rot + ratio 0.9 + search | 84 [79-90] | 57 | 95 | 100 | 85 |

Paired bootstrap on these pairs (points of success rate, 95% interval): v2+LightGlue vs SIFT overall -5.6 [-10.0, -1.2] and on scale -22.5 [-35.0, -10.0], so SIFT is still better, and the gap is the scale category.
v2 vs aliked_rot (both LightGlue + search): +3.1 [-0.6, +6.9] overall and +10.0 [0.0, +22.5] on scale, which is a hint of a real improvement but not separable overall.
(On the first 80 synthetic pairs, seed 0, adding the scale search lifted aliked_rot + LightGlue from 84 to 90 overall, with scale from 35 to 60. The fresh pairs give 86 for the same configuration, so the effect size is uncertain.)

**Fresh real photos: MegaDepth-1500, 60 pairs, seed 1, second image rotated randomly** (640 px, 1024 keypoints, MAGSAC++ at 0.25 px for every row, the threshold fixed on the development pairs; the pairs were sampled with `--exclude-from` so none of the development pairs appears; full sweep and all comparisons: `results/rot_md_fresh_report.md`):

| config | AUC@5 [95% CI] | AUC@10 | AUC@20 | rotation picked right |
|---|---|---|---|---|
| SIFT + ratio 0.8 | 27.9 [19.2-36.1] | 41.6 | 57.8 | |
| stock ALIKED + LightGlue, upright pair (reference) | 58.8 [50.2-66.3] | 73.7 | 84.8 | |
| stock ALIKED + LightGlue, rotated, no search | 14.7 [7.9-21.9] | 21.1 | 26.3 | |
| stock ALIKED + LightGlue, rotated, rotation search | 46.3 [37.6-53.5] | 65.3 | 78.9 | 93% |
| aliked_rot (authors' weights) + LightGlue, upright pair | 56.6 [48.6-63.9] | 72.5 | 82.7 | |
| aliked_rot + LightGlue, rotated, rotation search | **51.6** [41.9-59.5] | 68.8 | 81.8 | 87% |
| v1 + LightGlue, rotated, rotation search | 44.7 [35.3-52.0] | 61.9 | 75.6 | 92% |
| v2 + LightGlue, upright pair | 60.2 [50.6-67.9] | 75.0 | 85.8 | |
| v2 + LightGlue, rotated, no search | 20.1 [11.6-28.0] | 25.0 | 29.6 | |
| v2 + LightGlue, rotated, rotation search | 46.1 [36.4-54.9] | 61.3 | 75.0 | 85% |
| stock ALIKED + ratio 0.9, rotated, rotation search | 27.0 [18.3-34.6] | 37.9 | 51.3 | 92% |
| aliked_rot + ratio 0.9, rotated, rotation search | 46.6 [38.0-54.9] | 62.8 | 74.1 | 97% |
| v1 + ratio 0.9, rotated, rotation search | 37.1 [28.8-44.4] | 54.5 | 66.4 | 92% |
| v2 + ratio 0.9, rotated, rotation search | 38.2 [28.2-47.1] | 54.4 | 66.9 | 92% |

Paired bootstrap differences in AUC@5 (same 60 pairs, 2000 resamples):

| comparison | difference |
|---|---|
| v2 + LightGlue + search vs SIFT | +18.2 [+5.7, +30.5] |
| v2 + ratio + search vs SIFT | +10.3 [-1.2, +22.5] (not separable) |
| aliked_rot + LightGlue + search vs SIFT | +23.7 [+13.7, +34.1] |
| aliked_rot + ratio + search vs SIFT | +18.7 [+8.9, +29.1] |
| stock ALIKED + LightGlue + search vs SIFT | +18.4 [+7.1, +29.8] |
| v1 + LightGlue + search vs SIFT | +16.8 [+5.1, +28.9] |
| v2 vs aliked_rot, both LightGlue + search | -5.5 [-14.1, +2.6] (not separable) |
| v2 vs aliked_rot, both ratio + search | -8.4 [-16.6, -0.4] |
| v2 vs v1, both LightGlue + search | +1.4 [-5.4, +7.5] (not separable) |
| v2 vs stock ALIKED, both LightGlue + search | -0.2 [-7.8, +7.2] (not separable) |
| v1 vs aliked_rot, both LightGlue + search | -6.9 [-15.0, +0.5] (not separable here; separable on the development pairs) |
| stock ALIKED + LightGlue: search vs no search | +31.5 [+22.9, +40.8] |
| aliked_rot + LightGlue, search on a rotated pair vs the upright pair | -4.9 [-10.6, +0.7] |

On these real-photo runs only the rotation search was used (MegaDepth pairs have small scale differences); the joint scale search was evaluated on the synthetic pairs only.

**What round two says, frankly.**
- v2 beats SIFT on rotated real photos with LightGlue (+18.2 [+5.7, +30.5]) but not separably with the plain ratio test (+10.3 [-1.2, +22.5]). It still loses to SIFT on synthetic pairs (89 vs 94), entirely because of scale (SIFT 88, v2 65 to 68).
- v2 is not an improvement over what already exists. It is level with stock ALIKED plus the search (-0.2 [-7.8, +7.2]) and with my v1 (+1.4 [-5.4, +7.5]), and its point estimate is 5.5 points behind the authors' rotation weights with LightGlue (not separable) and 8.4 points behind with the ratio test (separable). The honest summary is "no better than stock, probably worse than the authors' weights".
- The wider-scale training did what it was designed to do in distribution (zoom-out tolerance in the tables above) and bought nothing I can measure on real photos.
- The best system found is still the authors' rotation weights + rotation search + LightGlue (51.6, +23.7 over SIFT). I would deploy that and not my checkpoints.
- Rotation search alone is the big lever: stock ALIKED goes from 14.7 to 46.3 (+31.5 [+22.9, +40.8]) on fresh pairs. Training adds nothing I could measure on top.
- Two of my earlier statements did not survive the corrected threshold protocol and the fresh pairs: "v1 beats SIFT by +20" (now +10.5 on the development pairs, +16.8 on fresh pairs) and "v2 ties the authors' weights" (now: probably worse, not separable with LightGlue).

**Limits of round two.** 60 real pairs from two MegaDepth scenes; one seed per evaluation; one training run per model (no variance estimate for the fine-tunes); the in-distribution tolerance tables use 16 crops per setting; the synthetic evaluation reuses the same five source photographs with new warps. The v1 and v2 checkpoints are paired with LightGlue weights trained for the stock ALIKED descriptor.
No ablation separates the effect of the wider scale range from the effect of simply training longer. The search grid and the training mix were chosen after looking at the development pairs; the pixel threshold was fixed on them and not changed afterwards.
After a sandbox restart the last 4 of the 60 fresh pairs were completed with `--resume` (the first 56 pairs were verified unchanged).
Weights: `checkpoints/aliked_rot4.pt` (extractor name `alikedft_aliked_rot4` with `SSBENCH_CKPT_DIR=checkpoints`); licence and provenance in `NOTICE.md`.

## Round three: where the fine-tune failed (detector or descriptor), and a steerer instead of the rotation search

Two questions from round two. Which half of my fine-tune is to blame, the detector or the descriptor? And can the 4x rotation search
(four network passes for the second image) be replaced by a steerer (one pass, then a linear map on the descriptors)?

**Diagnostics with exact ground truth** (`diagnose.py`). I took 30 held-out COCO crops and 30 MegaDepth photos (384 x 384 center crops) and
warped each by a known rotation or scaling about the center. Three measurements, each at 3 px:
- detector repeatability: each model's own keypoints, visible in both images;
- descriptor accuracy at ground-truth points: one fixed set of points, the same for every model, and each model describes them in both images;
- matching score: both stages together.

SIFT positions that carry several orientations are counted once. MegaDepth images are only used for diagnostics here; nothing was tuned on them. Full tables: `results/diagnose_report.md`.

MegaDepth photos, rotation (%):

| model | repeatability 30 / 45 / 60 deg | descriptor accuracy 30 / 45 / 60 deg | matching score 30 / 45 / 60 deg |
|---|---|---|---|
| stock ALIKED | 68.8 / 46.1 / 26.1 | 85.8 / 21.4 / 0.6 | 55.5 / 6.4 / 0.0 |
| authors' rotation weights | **80.0 / 78.7 / 77.8** | 97.1 / 92.1 / **78.3** | **77.5 / 71.9 / 57.7** |
| my v1 | 73.8 / 65.2 / 50.2 | **98.8 / 95.6** / 67.8 | 71.9 / 59.9 / 27.7 |
| my v2 | 74.1 / 64.3 / 49.1 | 98.7 / 95.4 / 67.8 | 71.8 / 58.8 / 26.8 |

The COCO crops show the same pattern. My fine-tunes made the descriptor better up to 45 degrees and made the detector much less rotation
repeatable. The detector loss dominates, so the full pipeline is worse than the authors' weights. A likely cause, untested: the score-map loss distilled
from the upright teacher, whose detections themselves are not rotation repeatable. On scale, stock ALIKED has the best descriptor; v2 recovered
much of what the rotation weights lose on zoom-out (0.35x: 42.6% vs 17.5%).

**Swapping halves on real photos** (`alikedhyb_<detector>__<descriptor>`; the same 60 fresh rotated MegaDepth pairs, rotation search, MAGSAC++ 0.25 px):

| detector / descriptor | LightGlue AUC@5 | ratio test AUC@5 |
|---|---|---|
| authors' / authors' | 51.6 | 46.6 |
| authors' / my v2 | **53.0** | **47.0** |
| my v2 / authors' | 50.6 | 32.8 |
| my v2 / my v2 | 46.1 | 38.2 |

Paired differences:
- My v2 descriptor on the authors' detector, compared with my full v2: +6.9 [-1.5, +16.5] with LightGlue and +8.8 [-0.5, +17.5] with the ratio test. Both point the same way, but neither interval excludes zero.
- My detector under the authors' descriptor, compared with the authors' full model: -13.8 [-22.9, -5.1] with the ratio test, which is separable, and -1.0 with LightGlue.
- The best combination, the authors' detector with my descriptor, is level with the authors' model: +1.4 [-5.1, +7.8].

Verdict: the detector is what my fine-tune broke. My descriptor is at best equal to theirs on real photos. The next training run should freeze the detector and train only the descriptor.

**Steerer** (`steerer.py`; Bokman et al., setting A: the descriptor is frozen and only a linear map is fitted). For each model I fitted
M_k (k = 1, 2, 3) so that describing an image rotated by k x 90 degrees is approximately M_k times the descriptor of the unrotated image.
The fit used 300 COCO training images (about 120,000 point pairs), and the method was chosen on 60 other training images. The 100 held-out images and MegaDepth were not used.

| model | unsteered accuracy at 90 / 180 / 270 deg (%) | steered (%) | one map, applied k times (%) |
|---|---|---|---|
| stock ALIKED | 0.3 / 0.7 / 0.3 | 97.0 / 97.5 / 96.7 | 96.2 (mean) |
| authors' rotation weights | 3.1 / 0.7 / 4.8 | 98.7 / 98.2 / 98.5 | 98.0 |
| my v2 | 2.7 / 0.5 / 2.8 | 97.3 / 97.6 / 97.1 | 95.6 |

A single linear map, applied k times, predicts the descriptor of a 90-degree-rotated image well. This holds even for the upright ALIKED weights.
Fitting each k separately was about 1 point better and is what the stored files use.

But on real pose estimation it loses clearly to the search (same 60 fresh rotated pairs, 0.25 px; `results/rot_md_fresh_steer_hybrid_report.md`):

| model + matcher | search AUC@5 | steer AUC@5 | steer minus search |
|---|---|---|---|
| authors' weights + LightGlue | 51.6 | 42.3 | -9.3 [-18.1, -1.1] |
| authors' weights + ratio test | 46.6 | 32.0 | -14.6 [-22.5, -7.3] |
| stock ALIKED + LightGlue | 46.3 | 24.3 | -21.9 [-30.4, -14.2] |
| my v2 + LightGlue | 46.1 | 25.1 | -21.0 [-31.0, -11.3] |

Steering still beats doing nothing (stock ALIKED + LightGlue: +9.6 [+4.5, +15.5] over no search), and the authors' weights with a steerer still beat SIFT (+14.4 [+3.6, +24.8]).
It is 4.0x faster for the extraction step (0.42 s against 1.69 s per 640 px image on 2 CPU cores, `steerer.py time`; matching cost is the same for both).

Why it loses: the steering error adds to the error from the residual rotation left after the 90-degree step. At ground-truth points on MegaDepth photos, with a 30-degree residual,
the steered descriptor reaches 60 to 83% accuracy, against 86 to 99% when the image is actually rotated back. The benchmark's residuals run up to 45 degrees.
The steerer paper also trains the descriptor and the steerer together (its settings B and C), which I did not do.

**What round three says, frankly.**
- The diagnostic answered its question. The fine-tune's failure is the detector (rotation repeatability), not the descriptor. Swapping in the authors' detector recovers about 7 points, and the hybrid
  is the best point estimate measured on these pairs (53.0). It is not separable from the authors' model, so it is not a new best system.
- A frozen-descriptor steerer is a real 4x saving in extraction, but on real photos it costs 9 to 22 AUC@5 points. Use the search unless extraction time is the binding constraint.
- Limits: diagnostics use synthetic similarity warps (no viewpoint change, no lighting change) on 30 + 30 images. The pose results are one set of 60 pairs from two scenes. The steerers are fitted on COCO only.

## Round four: a descriptor-only fine-tune (v3), a two-pass rotation search, and multi-scale detection

Three follow-ups to round three. All are evaluated on the same 60 fresh rotated MegaDepth pairs, with MAGSAC++ at 0.25 px.
The synthetic scale category was re-run with SIFT and the single-scale models in the same run (40 pairs). Reports:
`results/rot_md_fresh_round4_report.md`, `results/rot_synth_scale_report.md` and `results/diagnose_v3_report.md`.
The settings for all three were fixed before any of them was evaluated. These fresh pairs have now served several comparisons, though nothing was tuned on them.

**v3: train only the descriptor, keep the authors' detector frozen.** Round three showed that my fine-tunes broke the detector.
v3 starts from the authors' rotation weights (aliked-n16rot) and uses the v2 scale mix. The training points are the frozen n16rot detector's keypoints on A,
and the targets are the upright aliked-n16 descriptors at those points, so the descriptors stay in the space the LightGlue weights expect. There is no score-map loss.
It is deployed as `alikedhyb_aliked_rot__alikedft_aliked_rot5` (their detector, my descriptor; `finetune.py --points-from aliked-n16rot --desc-only`).
Training ran 1000 steps on 2 CPU cores. In-distribution validation went from 53.8 to 63.9 correct matches per pair and plateaued after about 250 steps.

| test | authors' rotation weights | v3 (their detector, my descriptor) | difference |
|---|---|---|---|
| rotated MegaDepth, LightGlue + search, AUC@5 | 51.6 | **54.4** | +2.8 [-4.9, +10.2] |
| rotated MegaDepth, ratio test + search, AUC@5 | 46.6 | 42.9 | -3.7 [-10.2, +2.6] |
| synthetic scale pairs, LightGlue, success % | 50 | 52 | +2.5 [0.0, +7.5] |
| synthetic scale pairs, ratio test, success % | 20 | 42 | +22.5 [+10.0, +35.1] |
| descriptor accuracy at ground-truth points, MegaDepth photos, 45 / 60 deg | 92.1 / 78.3 | 96.4 / 77.9 | |
| descriptor accuracy at ground-truth points, MegaDepth photos, scale 0.35 / 0.5 | 17.5 / 66.0 | 57.4 / 91.0 | |

v3 is the highest AUC@5 on rotated real photos of anything I have run, and it beats SIFT by +26.5 [+16.9, +35.9]. But it is not separable from the authors' model,
and it is worse with the ratio test. It also matches v2's descriptor on the same detector (+1.4 [-6.8, +9.6]).
The descriptor clearly gained on scale. The full pipeline gains little there, because the authors' detector is itself weak on large zoom
(its repeatability at 2.83x is 66% against 80% for stock ALIKED, round three).

**steer2: use the steerer only to choose the rotation, then describe once more.** The second image is described once. Its four steered candidates are scored with cheap
ratio-test match counts, and only the winning rotation is re-extracted for real. That is 2 network passes (1 when no rotation is needed) and one call of the final matcher,
against 4 passes and 4 matcher calls for the search.

| model + matcher | search | steer (round three) | steer2 | steer2 minus search |
|---|---|---|---|---|
| authors' weights + LightGlue | 51.6 | 42.3 | 51.2 | -0.5 [-5.4, +4.0] |
| v3 + LightGlue | 54.4 | | 53.8 | -0.6 [-3.9, +1.9] |
| authors' weights + ratio test | 46.6 | 32.0 | 41.6 | -5.0 [-10.0, -0.6] |
| stock ALIKED + LightGlue | 46.3 | 24.3 | 38.9 | -7.4 [-13.5, -2.6] |
| stock ALIKED + ratio test | 27.0 | 10.2 | 25.4 | -1.6 [-4.1, -0.0] |

With LightGlue on the rotation-trained descriptors, steer2 matches the full search at half the network passes and a quarter of the LightGlue calls.
Elsewhere it loses 2 to 7 points. The cause is the rotation choice: it is right 82 to 83% of the time, against 87 to 97% for the search.
Choosing with LightGlue instead of the ratio test might close that gap, at more cost. I have not tested it.

**Multi-scale detection (`alikedms_<model>`).** The base model runs on a pyramid of shrink factors 1, 0.71, 0.5, 0.35 and 0.25. The keypoint budget is split by level area,
and the keypoints are mapped back to the full image. The extraction cost is about 2x.

| test | single scale | multi-scale | difference |
|---|---|---|---|
| synthetic scale, stock ALIKED + LightGlue | 68 | 68 | +0.0 [-12.5, +12.5] |
| synthetic scale, stock ALIKED + ratio test | 50 | 65 | +15.0 [+2.5, +27.5] |
| synthetic scale, authors' weights + LightGlue | 50 | 57 | +7.5 [0.0, +17.5] |
| synthetic scale, authors' weights + ratio test | 20 | 52 | +32.5 [+17.5, +47.5] |
| rotated MegaDepth, authors' weights + LightGlue, AUC@5 | 51.6 | 50.2 | -1.5 [-8.9, +6.0] |

The pyramid fixes the ratio-test pipelines on scale and costs nothing detectable on real photos. It does not help stock ALIKED with LightGlue, which already handled what it could.
SIFT still scores 88% on these scale pairs. The best learned row is 20 points behind (-20.0 [-35.0, -7.5]).
Consistent with round two, the remaining failures are large zoom-ins, where the zoomed image has too little detail left.

**What round four says, frankly.**
- v3 is the first fine-tune that is not worse than the authors' weights. Keeping their detector and training only the descriptor fixed what v1 and v2 broke.
  It is better on scale at the descriptor level, and it has the best point estimate on rotated real photos. That gain is within the noise of 60 pairs, so I cannot claim it beats them.
- steer2 is the practical win. It matches the 4x search for the rotation-trained models with LightGlue at about half the cost.
- Multi-scale detection is worth it only with the ratio-test matcher. Against SIFT on large zoom it is not enough.
- Limits: one training run for v3, 60 real pairs from two scenes, 40 synthetic scale pairs, and the scale-only synthetic re-run (rotation, viewpoint and illumination were not re-run for these models).

## Round five: Ziggurat, a classical-technique detector on top of the aliked-n16rot score map (negative result)

Question: can the authors' rotation-trained detector be improved without training, by borrowing classical techniques from SIFT and ORB?
`detector.py` builds keypoints from the aliked-n16rot score map, with each technique as a switch. Extractor names are `alikedzig_<preset>__<descriptor>`.

| switch | technique and source |
|---|---|
| c4 | rotation pooling: the score map is averaged over the image rotated by 0, 90, 180 and 270 degrees (exactly equivariant to 90-degree turns) |
| pyr / ss | an image pyramid (scale-space octaves, as in SIFT); `ss` keeps only candidates that beat a 3x3 window on the neighbouring pyramid levels (the Difference-of-Gaussians extremum test in x, y and scale), and describes each point at its own level |
| sub | SIFT's quadratic sub-pixel refinement |
| edge | SIFT's Hessian edge rejection (curvature ratio r = 10) |
| anms | ORB-style spatial spread: adaptive non-maximal suppression |

RANSAC and MAGSAC++ are geometry estimators, not detector techniques; MAGSAC++ stays the estimator after matching. KAZE's nonlinear diffusion was not implemented, because it is too slow for this CPU budget.
All rows use the v3 descriptor, so only the detector changes. The baseline is the stock aliked-n16rot detector with the v3 descriptor (54.4 AUC@5 on the fresh rotated pairs, round four).

**Ablation on the diagnostics.** 20 held-out COCO crops and 20 MegaDepth development images; 3 px tolerance; mean %. Full tables: `results/diagnose_ziggurat_report.md`.

| MegaDepth images | repeatability, rot 15-60 | repeatability, zoom-out | repeatability, zoom-in | matching score, rot 15-60 | matching score, zoom-out | matching score, zoom-in |
|---|---|---|---|---|---|---|
| stock detector (v3 hybrid) | 79.8 | 84.1 | 78.9 | 73.1 | 66.4 | 72.1 |
| base (my re-implementation, whole-pixel positions) | 79.5 | 84.3 | 78.9 | 72.7 | 66.5 | 71.5 |
| sub / edge / anms / classic (all three) | within 2 points of base | | | | | |
| pyr (plain pyramid) | 53.0 | 57.2 | 66.2 | 55.8 | 55.1 | 61.1 |
| ss (scale-space selection) | 72.7 | 82.5 | 78.3 | 63.7 | 67.2 | 67.6 |
| c4 (rotation pooling) | **90.2** | 88.7 | 71.9 | **82.4** | 71.5 | 67.2 |
| full (all switches) | 87.0 | **89.1** | **81.6** | 75.5 | **75.9** | **73.5** |

On these measurements, rotation pooling and the full combination look like clear detector improvements.
COCO crops show the same pattern; rotation pooling raises repeatability at 90 to 180 degrees from 70% to 98%.
I fixed `c4` and `full` as the two candidates before the fresh-pair runs.

**Fresh rotated MegaDepth pairs** (60 pairs, rotation search, MAGSAC++ 0.25 px; `results/rot_md_fresh_ziggurat_report.md`):

| detector | LightGlue AUC@5 | vs stock detector | ratio test AUC@5 | vs stock detector |
|---|---|---|---|---|
| stock aliked-n16rot | **54.4** | | **42.9** | |
| c4 | 47.5 | -6.9 [-15.0, +1.5] | 39.3 | -3.6 [-10.1, +3.5] |
| c4sub (added afterwards, see below) | 49.4 | -5.0 [-12.4, +1.9] | 41.8 | -1.1 [-7.3, +5.5] |
| full | 47.8 | -6.6 [-15.6, +2.4] | 39.6 | -3.3 [-11.9, +5.0] |

**Synthetic scale pairs** (40 pairs, success %; `results/rot_synth_scale_zig_report.md`): stock detector 52 (LightGlue) / 42 (ratio test).
`full` scored 55 / 60: +2.5 [-5.0, +10.0] with LightGlue and +17.5 [+7.5, +30.0] with the ratio test. `c4` scored 50 / 42 and `c4sub` 55 / 42.
SIFT scored 88, so `full` is still 32.5 points behind (-32.5 [-47.5, -17.5]). Stock ALIKED on a plain pyramid (round four) scored 68.

**Why the diagnostic gains did not carry over.** The first `c4` result prompted a localisation check on 10 MegaDepth development images.
I measured the error of mutually-nearest repeated keypoints after an exact sub-pixel shift. My `base` and `c4` presets keep whole-pixel positions,
with a median error of 0.69 px and 49% under 0.5 px. Adding SIFT's quadratic refinement (`sub`) cuts this to 0.20 px with 94% under 0.5 px.
The stock detector refines its peaks too, and the pose metric at 0.25 px punishes whole-pixel positions, while the 3 px diagnostics cannot see the difference.
`c4sub` (rotation pooling plus sub-pixel refinement) was therefore added **after** seeing the `c4` fresh-pair result. It recovers part of the gap but is still below the stock detector.
It also finds fewer LightGlue matches (294 against 346), as `c4` (292) and `full` (286) do. My best guess, untested, is that LightGlue's learned weights and the
stock detector's keypoint statistics fit each other, and a different keypoint distribution costs more than the better repeatability gains.

**What round five says, frankly.**
- The classical additions improve what the diagnostics measure: repeatability and 3 px matching score, especially rotation pooling under rotation.
  They do not improve pose accuracy on real photos. All three variants are 5 to 7 AUC@5 points below the stock detector, though none is separable on 60 pairs.
- The one robust gain is `full` with the ratio-test matcher on synthetic scale pairs (+17.5, separable). That repeats round four's finding that a pyramid helps the ratio test on scale.
- Sub-pixel refinement, edge rejection and ANMS do nothing measurable on their own beyond what the stock detector already does.
- Lesson for the benchmark: detector diagnostics at 3 px are not a proxy for pose accuracy at sub-pixel thresholds. Tune detectors on pose, or at least on
  sub-pixel localisation error.
- Keep the stock aliked-n16rot detector. The descriptor (v3), steer2 and LightGlue are where the gains were.

## Round six: post-match keypoint refinement (negative result)

Round five showed that keypoint localisation, not repeatability, limits pose accuracy at sub-pixel thresholds.
So round six leaves the detector alone and refines matched keypoints after matching (`refine.py`, configs suffixed `+refG` / `+refL`).
For each match, a patch of the second image is warped into the first image's frame and the sub-pixel shift is found by normalised cross-correlation with a quadratic peak fit.
The warp is the global similarity (`refG`) or a local affine fitted to the 12 nearest matches (`refL`). A shift is accepted only when the correlation is at least 0.6.
The refinement runs on the rotated image the system actually receives, and the refined points are mapped back only for scoring. The matches themselves do not change.
Both settings were fixed in advance. On the development pairs, refG had the higher mean change, so it was the selected setting.

| AUC@5 change from refinement (0.25 px) | development pairs, refG | fresh pairs, refG | fresh pairs, refL |
|---|---|---|---|
| SIFT + ratio test | +0.4 | +1.3 [-5.3, +8.2] | +0.4 |
| authors' weights + LightGlue + search | +4.6 [+0.5, +9.5] | +0.3 [-4.1, +5.3] | -4.1 [-8.9, +0.6] |
| authors' weights + ratio test + search | +0.6 | -2.1 [-8.7, +4.5] | -1.0 |
| v3 + LightGlue + search | -2.3 | -3.7 [-11.7, +4.6] | -2.8 |
| v3 + ratio test + search | +9.9 [+1.8, +18.6] | +1.7 [-5.8, +9.0] | -1.2 |

About 65 to 75% of matched keypoints moved. The synthetic tests show the refinement does what it should: keypoints perturbed by up to 1.5 px come back within 0.2 px.
On real wide-baseline pairs, though, the two separable development gains did not replicate on fresh pairs, and every fresh-pair change is within noise.
My reading, untested: a 17 x 17 patch under a single similarity or affine warp is too crude for real viewpoint changes, so the correlation peak is no more accurate than the learned detector's own sub-pixel estimate.
Feature-metric refinement on learned dense features, or a learned refiner, would be the next thing to try; both need more compute than this sandbox has.
The episode is also a reminder of why the fresh pairs exist: development gains of +5 to +10 points on 60 pairs can be noise.
Reports: `results/rot_md_dev_refine_report.md` and `results/rot_md_fresh_refine_report.md`.

## Round seven: DASH, a fast CPU feature, against the learned stack

DASH (`src/dashcv`, C++ in `native/dash`, design notes in [`dash_design.md`](dash_design.md)) replaces SIFT's detector and descriptor without a network:
det-Hessian blobs on an aliasing-safe pyramid, gradient histograms at three support sizes, and one learned 128 x 384 projection.
Two extractors were added: `dash`, and `dash_rootsift` (DASH keypoints with RootSIFT descriptors), which works with the LightGlue weights trained for SIFT.

Same 1500 pairs, size, keypoint budget and MAGSAC++ protocol as the full run. ALIKED and DISK rows are the stored results; re-running RootSIFT here reproduced its stored 40.8 and 177.7 matches exactly.
DASH's settings were chosen on scene 0015, so scene 0022 is its held-out scene.

| config, AUC@5 | scene 0022 (900) | scene 0015 (600) | all 1500 |
|---|---|---|---|
| ALIKED + LightGlue | 56.0 | 74.7 | **63.5** |
| DASH keypoints, RootSIFT descriptors + LightGlue | **56.2** | 60.0 | 57.7 |
| RootSIFT + LightGlue | 54.3 | 58.3 | 55.9 |
| ALIKED + ratio 0.9 | 46.6 | 66.7 | 54.6 |
| DASH + ratio 0.9 | 45.5 | 47.8 | 46.4 |
| RootSIFT + ratio 0.8 | 40.2 | 41.9 | 40.8 |

- **DASH beats RootSIFT** with the ratio test: +5.6 [+3.9, +7.3] on all pairs, +5.3 [+3.1, +7.5] on scene 0022.
- **DASH does not beat ALIKED.** Overall it is 8.2 points behind with the ratio test [-10.1, -6.3]. The two are level on scene 0022 (-1.1 [-3.4, +1.4]) and far apart on scene 0015, the scene DASH was tuned on, so tuning does not explain the gap.
- **DASH keypoints help LightGlue a little:** +1.9 [+0.4, +3.3] over RootSIFT + LightGlue on all pairs. That stack is still 5.7 points behind ALIKED + LightGlue overall [-7.4, -4.2], and level on scene 0022.
- **Rotation (60 fresh pairs, 0.25 px):** DASH 34.0, SIFT 27.9, difference +6.1 [-3.8, +16.2], not separable. Stock ALIKED + LightGlue without a rotation search scores 14.7. The best system here (v3 + steer2) is 19.9 points ahead of DASH.
- **Zoom of 2x to 4x (40 synthetic pairs):** DASH 85%, SIFT 88%, not separable. The best learned configuration is at 68%.

Median time per image on a 2-core CPU, 2048 keypoints (`results/dash_timing.json`):

| | 1024 px | 1600 px |
|---|---|---|
| DASH | 24 ms | 48 ms |
| RootSIFT | 105 ms | 266 ms |
| ALIKED | 934 ms | 2522 ms |
| ratio-test matching, per pair | 12 to 21 ms | 18 to 20 ms |
| LightGlue, per pair | 2.1 to 2.8 s | 2.8 to 3.3 s |

There are no LightGlue weights for the DASH descriptor. Training them is the obvious next experiment and needs a GPU.
Reports: `results/md1500_full_1600_dash_report.md`, `results/rot_md_fresh_dash_report.md`, `results/synth_dash_report.md`.

## Round eight: closing the gap to ALIKED

A diagnosis on 180 pairs (1024 px) came first. ALIKED's descriptor on DASH keypoints scored no better than DASH's own (46.0 against 47.3), which I read as a gap in which keypoints are kept. That reading is weak: ALIKED's descriptor was only ever trained on its own keypoints.
Dropping orientation and raising the budget both helped. Three changes were then tested in full:

1. **`dash_upright`**: no orientation. It assumes upright photos, as ALIKED does, and gives up rotation invariance.
2. **8192 keypoints** instead of 2048.
3. **`dash3d`**: the projection refitted, and a small keypoint scorer (384 raw values + 6 context numbers, 64 hidden units) trained, on 40 posed MegaDepth scenes that are not in MegaDepth-1500 (32 to train, 8 to choose settings). DASH detects twice the budget and the scorer keeps half (`dash_train.py`).

ScanNet-1500 (indoor) was scored once at the end and influenced no choice. Every method is shown at its better ratio threshold, 0.8 or 0.9.

| AUC@5, ratio-test matching | MegaDepth, 2048 | MegaDepth, up to 8192 | ScanNet, 2048 |
|---|---|---|---|
| DASH upright | 51.5 | **58.9** | **14.2** |
| DASH 3D-trained | **55.9** | 58.8 | 13.6 |
| ALIKED, default threshold | 54.9 | 54.2 | 11.9 |
| ALIKED, low threshold (fills the budget) | same keypoints | 51.8 | 11.3 |
| DASH, round seven | 47.7 | not run | not run |
| RootSIFT | 40.8 | not run | 10.8 |

- **Best against best on MegaDepth:** DASH upright at 8192 beats ALIKED at 2048 by +4.0 [+2.4, +5.6].
- **At an equal 2048 on MegaDepth:** level. `dash3d` is +1.1 [-0.6, +2.7] ahead of ALIKED; `dash_upright` is 3.3 behind [-5.1, -1.6].
- **ScanNet:** DASH upright beats ALIKED by +2.4 [+1.3, +3.6].
- **What each change gave on MegaDepth:** upright +3.9 [+2.4, +5.5]; 3D training +4.4 [+2.7, +5.9] at 2048 keypoints, nothing at 8192 (-0.1 [-1.5, +1.4]) and nothing on ScanNet (-0.6 [-1.6, +0.5]).
- **By scene:** ALIKED is still ahead on scene 0015 at 2048 keypoints (66.6 against 61.4).
- **ALIKED + LightGlue (63.5) is still ahead of every DASH variant on MegaDepth.**

| 1600 px, 2-core CPU | extraction per image | matching per pair | full pair |
|---|---|---|---|
| DASH upright, 8192 | 72 ms | 537 ms | 0.7 s |
| DASH 3D-trained, 2048 | 58 ms | 29 ms | 0.15 s |
| ALIKED, 2048 | 2462 ms | 30 ms | 5.0 s |

**Correction: match order matters.** MAGSAC++ samples matches by index, so reordering the same matches changes the score, by a standard deviation of 0.3 to 0.8 points on 1500 pairs.
The tables above use one order. Averaged over 5 shuffled orders, the leads over ALIKED shrink: MegaDepth best against best +3.1 [+2.2, +4.2] (57.8 against 54.7), MegaDepth at 2048 +1.1 [-0.0, +2.2],
ScanNet +1.9 [+1.1, +2.8] (13.9 against 12.0). Use these. The effect is larger on the 60-pair rotation tables of earlier rounds, which were not re-run. See `results/match_order.md`.

Caveats: MegaDepth-1500 informed the upright and budget choices, so ScanNet is the clean test. ALIKED's 2048 and default-threshold 8192 rows here are cut from one low-threshold extraction; its 2048 score (54.9) is close to the 54.6 stored in the full run.
Reports: `results/dash3d_report.md`, `results/dash3d_timing.json`.

## Round nine: one rotation per photo pair, and a C++ core

**One rotation per pair** (`DashPairMatcher`). Upright DASH beats rotation-invariant DASH, but only on upright photos. Two photos differ by roughly one in-plane rotation, so it is enough to find that one angle:
match the 2048 strongest keypoints with per-keypoint orientations, let the angle differences vote, then describe the first photo at 0 and the second at the voted angle.
All 1500 MegaDepth pairs, second photo turned by a random angle, mean over 3 match orders:

| DASH, AUC@5 | second photo turned | second photo as taken |
|---|---|---|
| one orientation per keypoint, 8192 | 56.7 | not run |
| **one rotation per pair, 8192** | **58.4** | 57.7 |
| assumed upright, 8192 | not run | 57.5 |
| one orientation per keypoint, 2048 | 46.9 | not run |
| **one rotation per pair, 3D-trained, 2048** | **55.3** | not run |
| assumed upright, 3D-trained, 2048 | not run | 55.3 |

- Against one orientation per keypoint: +8.4 [+7.1, +9.7] at 2048, +1.7 [+0.8, +2.5] at 8192.
- Turned photos cost nothing measurable: +0.0 [-0.9, +0.9] at 2048 against upright photos. On photos that are upright anyway, finding the angle costs nothing either: +0.2 [-0.6, +1.0].
- The voted angle is within 15 degrees of the true turn on 99.3% of pairs, and does as well as being told the turn (+0.6 [-0.2, +1.5]).
- The turn is a pure in-plane rotation of one photo. ALIKED was not run on these 1500 turned pairs. MegaDepth-1500 informed earlier DASH choices. Report: `results/pair_rotation_report.md`.

**C++ core** (`native/`, `src/ssbench/_native`). Profiling chose what to port. Pose estimation was already C++ in OpenCV and the networks already run in PyTorch, so they were left alone.
Every ported function keeps its Python version, used when the extension is not built or `DASHCV_NATIVE=0`, and tests hold the two together. DASH itself now has a NumPy version (`dash/pure.py`).
2 CPU cores:

| | Python | C++ | |
|---|---|---|---|
| ratio matching, 2048 x 2048 | 28 ms | 6.3 ms | 4.5x |
| ratio matching, 8192 x 8192 | 485 ms | 108.8 ms | 4.5x |
| match refinement, 700 matches | 80 ms | 5.3 ms | 15x |
| bootstrap, 2000 x 1500 errors | 138 ms | 19.7 ms | 7.0x |
| nearest points, 2048 x 2048 | 117 ms | 3.3 ms | 36x |
| point spreading (ANMS), 8000 | 299 ms | 2.6 ms | 117x |
| crowding counts, 8000 | 26 ms | 2.6 ms | 10.0x |
| whole DASH pair, 8192 keypoints, 1600 px | 680 ms (C++ features, PyTorch matching) | 215 ms, or 243 ms with the rotation search | 3.2x |

ARM: the AVX2 code builds for Apple silicon and ARM Linux through SIMDe, with a hand-written NEON loop for matching (the translated one was slower than PyTorch).
All 286 tests pass on GitHub's Linux x86, Linux ARM and Apple silicon machines with PyTorch 2.15, and 233 pass with 53 skipped when the core is switched off. On the Mac, matching 8192 x 8192 takes 108 ms against 402 ms in PyTorch, and refinement 5 ms against 129 ms. These are single runs on shared machines.

## Round ten: a local consistency filter (AdaLAM)

The ratio test judges each match alone. AdaLAM (Cavalli et al., ECCV 2020) asks whether the matches around a confident one follow one local affine map, so good matches with a poor ratio survive.
It has no learned weights. `src/dashcv/adalam.py`, C++ and NumPy versions; on 50 real pairs both kept exactly the matches that kornia's version keeps, and C++ was 4 to 5 times faster than kornia.

**Choices.** 200 pairs of scene 0015, 8 variants. No setting beat the published ones by more than noise, so they are kept. Requiring kept matches to be mutual was best or close to best for every feature, so all features use that.
The ratio threshold per feature also comes from these pairs. Everything below is a mean over 3 match orders.

| AUC@5 | ratio test | AdaLAM | gain [95%] |
|---|---|---|---|
| **MegaDepth-1500, all pairs** | | | |
| DASH upright, 8192 | 58.1 | **60.9** | +2.8 [+2.0, +3.7] |
| DASH 3D-trained, 2048 | 56.2 | 57.0 | +0.9 [-0.2, +1.9] |
| ALIKED, 2048 | 54.5 | 54.8 | +0.2 [-0.6, +1.1] |
| RootSIFT, 2048 | 40.8 | 44.4 | +3.5 [+2.5, +4.6] |
| **MegaDepth scene 0022 only (900 pairs, used for no choice in this round)** | | | |
| DASH upright, 8192 | 52.9 | **55.6** | +2.8 [+1.5, +3.9] |
| ALIKED, 2048 | 47.3 | 46.5 | -0.8 [-2.0, +0.4] |
| ALIKED, low threshold, 8192 | 46.4 | 45.4 | -1.0 [-2.2, +0.2] |
| **ScanNet-1500 (used for no choice)** | | | |
| DASH upright, 2048 | 13.9 | **14.7** | +0.7 [-0.1, +1.5] |
| DASH 3D-trained, 2048 | 13.6 | 13.8 | +0.2 [-0.5, +1.0] |
| ALIKED, 2048 | 12.0 | 8.3 | -3.7 [-4.4, -2.9] |
| RootSIFT, 2048 | 11.1 | 10.3 | -0.8 [-1.5, -0.0] |

- DASH with AdaLAM against ALIKED's best score under any setting tried (picked on the test pairs, which favours ALIKED): +6.1 [+4.9, +7.2] on MegaDepth-1500, +2.7 [+1.7, +3.6] on ScanNet-1500.
- **The filter needs many matches.** The clear gains are for DASH at 8192 keypoints and RootSIFT outdoors. Indoors at 640 px, with a median of 44 ALIKED matches, it removes too many. A looser fallback (ratio 0.9 when fewer than 8 survive) only moved ALIKED from 8.3 to 8.6.
- In the shipped matcher (`DashPairMatcher(consistent=True)`, second photo turned at random, 1500 pairs): 58.4 to 60.5 at 8192 (+2.1 [+1.1, +3.0]) and 55.3 to 57.5 at 2048 with the 3D-trained model (+2.1 [+1.2, +3.1]).
- That 2048 gain is larger than the +0.9 above on cached features. The two differ in the turn, in matching by blob sign, and in the filter's input, and I did not separate these.
- Cost on 2 cores at 8192 keypoints: a pair goes from 195 to 210 ms. The filter alone, on 8192 synthetic matches: 587 ms in NumPy, 55 ms in C++.
- ALIKED + LightGlue (63.5, one match order) is still ahead. Reports: `results/adalam_report.md`, `results/pair_rotation_report.md`.

## Round eleven: LightGlue on DASH descriptors, a small CPU run

LightGlue has no weights for DASH descriptors. Two steps, both on 32 MegaDepth scenes outside MegaDepth-1500 (`src/ssbench/lg_train.py`):

1. **Head start, no training.** A least-squares map from DASH to upright RootSIFT descriptors (81% of the variance on photos left out) goes in front of LightGlue-SIFT. On validation scenes, recall of true matches rises from 24% to 79%.
2. **Small fine-tune.** 450 steps of 4 pairs, 1024 keypoints, loss on the last layer only, about 1.5 hours on 2 CPU cores. Validation loss 2.46, 1.96, 1.71, 1.64 at steps 0, 150, 300, 450: slowing, but not flat.

300 MegaDepth-1500 pairs (every fifth), 2048 keypoints, mean over 3 match orders:

| | AUC@5 / 10 / 20 |
|---|---|
| DASH 3D-trained + AdaLAM | 60.0 / 74.1 / 83.5 |
| DASH 3D-trained + LightGlue, head start only | 57.7 / 72.7 / 82.7 |
| **DASH 3D-trained + LightGlue, small fine-tune** | **61.3 / 75.7 / 85.0** |
| DASH keypoints with RootSIFT + stock LightGlue-SIFT | 59.2 / 73.8 / 83.8 |
| ALIKED + stock LightGlue | 65.6 / 78.5 / 86.8 |

- The fine-tune gains +3.6 [+1.4, +5.9] over the head start. Against AdaLAM (+1.3 [-0.7, +3.4]) and against RootSIFT descriptors (+2.1 [-0.2, +4.6]) it is not separable.
- ALIKED + LightGlue is still ahead by 4.3 [+1.7, +6.7]. Whether a full training closes that is open: 1,800 training pairs say nothing about where the curve ends.
- These 300 pairs are easier than the full set, so compare only within the table.

## Round twelve: the full LightGlue training on a rented GPU

`scripts/modal_lightglue.py`: 167 scenes, 20,000 steps of 32 pairs, 1024 keypoints, a loss on every layer, learning rate 1e-4, one A100 for about 1.5 hours, about $4.50. **It did not close the gap.**

- **It overfitted.** Validation loss was 2.72 at the start, 1.90 at step 3,000, then between 1.90 and 2.44 while training loss kept falling (1.89 to about 1.34). Recall of true matches on validation scenes stayed near 78%.
- The weights with the lowest validation loss (step 11,000, a rule fixed beforehand) are the "GPU run" below. Step 3,000 (58.5) and the last step (59.1) were also scored on the 300 pairs of round eleven, and are no better than step 11,000 (60.1) or the small run (61.3).

All 1500 pairs of each set, 2048 keypoints at most, mean over 3 match orders, AUC@5 / 10 / 20:

| | MegaDepth-1500 | ScanNet-1500 |
|---|---|---|
| DASH 3D-trained + AdaLAM | 57.0 / 72.0 / 82.7 | 13.8 / 27.7 / 41.9 |
| DASH 3D-trained + LightGlue, small CPU run | 58.3 / 73.3 / 83.8 | 17.5 / 34.1 / 50.0 |
| DASH 3D-trained + LightGlue, GPU run | 57.8 / 73.0 / 83.8 | 18.3 / 35.9 / 52.7 |
| ALIKED + LightGlue, default threshold | **63.1 / 76.2 / 85.5** | 17.2 / 32.8 / 48.2 |
| ALIKED + LightGlue, low threshold | not run | **20.0 / 37.7 / 54.3** |

- **Outdoors:** the GPU run is 5.3 [4.2, 6.4] behind ALIKED + LightGlue, and not separable from the small run (-0.5 [-1.3, +0.5]).
- **Indoors:** LightGlue is a real gain for DASH, +4.5 [+3.5, +5.4] over AdaLAM. It passes ALIKED at its default threshold (+1.0 [+0.0, +2.0]), but only because that keeps about 420 keypoints per photo at 640 px. With a low threshold (about 1,870) ALIKED leads by 1.8 [0.8, 2.7].
- Without LightGlue the extra keypoints do not help ALIKED indoors (11.6 against 12.0 with the ratio test), so the comparisons of rounds nine and ten stand.
- DASH's best outdoor result is still 8192 upright keypoints with AdaLAM (60.9, round ten), which needs no network.
- **Possible causes, none tested:** training photos of about 800 px against 1600 px in the test, a learning rate twice that of the small run, about 45,000 distinct pairs seen 14 times each, and LightGlue's stock weights having had far more varied training. The detector may also set the limit.

**Correction (added later):** `--seed` did not cover the random changes made to each training pair (swap, zoom, choice of keypoints), so the runs above cannot be repeated exactly. Fixed after they were made; the scores were measured on the saved weights and stand.

## Round thirteen: XFeat, and a correction about the pose estimator

XFeat (Potje et al., CVPR 2024) is the main rival for fast matching on a CPU. `src/ssbench/xfeat.py` runs the authors' code and weights, `bench_xfeat.py` the comparison.

**The estimator matters more than expected.** All earlier rounds use OpenCV's MAGSAC++ at 0.25 px. XFeat's authors use PoseLib's LO-RANSAC with looser thresholds, and with MAGSAC++ XFeat's sparse score on MegaDepth is 30.0 instead of 41.5.
So here every method gets both estimators (thresholds from 0.25 to 6 px in total, not all of them for every method) and is shown at its own best setting. That setting is picked on the test pairs, for all methods alike.

**Published scores reproduce** with the authors' settings (AUC@5): MegaDepth 41.5 sparse and 49.7 semi-dense (published 42.6, 50.2); ScanNet 16.3 and 18.3 (published 16.7, 18.4).
ScanNet needed photos at full size (1296 px): the paper says VGA, but the script does not resize. At 640 px XFeat's sparse version reaches only 10.7.

| AUC@5 / 10 / 20, 1500 pairs, 3 match orders | MegaDepth-1500 | ScanNet-1500 |
|---|---|---|
| **DASH upright + AdaLAM** (8192 / 4096 keypoints) | 65.4 / 78.5 / 87.3 | 16.1 / 30.7 / 44.7 |
| XFeat sparse, authors' matching | 41.5 / 55.5 / 66.9 | 16.3 / 31.2 / 46.0 |
| XFeat sparse 8192 + AdaLAM | 48.3 / 60.9 / 70.4 | 12.8 / 25.8 / 39.1 (4096) |
| XFeat* semi-dense | 53.4 / 68.3 / 79.4 | 18.3 / 34.6 / 50.1 |
| XFeat + LighterGlue | 59.1 / 73.0 / 82.8 | **20.0 / 36.4 / 51.8** |
| ALIKED 2048, ratio test | 60.6 / 72.9 / 82.0 | 13.6 / 26.6 / 40.3 (640 px) |
| ALIKED 2048 + LightGlue | 65.8 / 78.5 / 87.2 | not run with PoseLib |

- **Outdoors DASH beats every XFeat variant**: +6.3 [+5.1, +7.6] over LighterGlue, +12.1 over XFeat*, +23.9 over sparse. On scene 0022 alone, which the filter settings never saw, +5.3 [+3.7, +6.9] over LighterGlue.
- **On MegaDepth-1500 DASH equals ALIKED + LightGlue** (this did not hold on unseen photos, see round fifteen): -0.3 [-1.4, +0.8]; +0.9 [-0.4, +2.3] on scene 0022, -2.2 [-3.7, -0.9] on scene 0015. DASH uses 8192 keypoints against 2048. With 2048 it is 4.7 behind.
- **Indoors XFeat wins**: DASH equals the sparse version (-0.2 [-1.3, +0.9]), and loses to XFeat* by 2.2 [1.2, 3.3] and to LighterGlue by 3.9 [2.8, 4.9].

Time on 2 CPU cores, median over 8 pairs, two photos plus matching, without pose estimation:

| | 640 px | 1296 px | 1600 px |
|---|---|---|---|
| DASH + AdaLAM | 30 ms (2048) | 136 ms (4096) | 315 ms (8192) |
| XFeat sparse | 160 ms | 525 ms | 385 ms at 1200 px |
| XFeat* | 900 ms | 1328 ms | 1425 ms |
| XFeat + LighterGlue | 1363 ms | 1714 ms | 1751 ms |
| ALIKED + LightGlue | | | 8332 ms |

DASH is C++ written for this kind of processor and XFeat is PyTorch. With its network in ONNX Runtime, XFeat's extraction would still take 2.3 to 3.6 times as long as DASH's (`scripts/time_xfeat_onnx.py`, estimated by swapping the network's time). On a GPU this comparison would look different; it was not measured.

**Correction to rounds nine to twelve.** Their margins hold for MAGSAC++ at 0.25 px only. With each side at its best estimator, DASH's lead over plain ALIKED is +4.9 [+3.7, +6.1] on MegaDepth, not +6.1, and +2.5 [+1.5, +3.5] on ScanNet.
At the same 2048 keypoints outdoors the two are level (+0.5 [-0.7, +1.8]). In the other direction, "ALIKED + LightGlue stays ahead" is no longer true outdoors for DASH at 8192.
The comparisons between DASH's own variants in earlier rounds were not repeated with PoseLib.

## Round fourteen: viewpoint correction, and guided rematching (dropped)

DASH describes square patches, so a slanted surface changes both what it detects and what it describes. Two ideas were built on AdaLAM's local maps and tuned on 400 pairs
from 8 MegaDepth scenes outside every benchmark (photos of about 900 px, 2,560 keypoints, PoseLib). AUC@5 against plain DASH + AdaLAM (38.7) there:

| idea | tuning pairs |
|---|---|
| guided rematching: match again near where the local map points, ratio test inside that circle (4 settings) | -1.6 to -0.3 |
| describe again through the local map, same keypoints | -0.6 [-2.3, +1.2] |
| **detect again** in a photo compressed to the other's view, up to 3 views | +2.7 [+1.5, +4.0] |
| the same, plus preset 2x compressions when the first pass finds under 60 matches | +4.4 [+2.5, +6.5] |
| control: twice the keypoints, no correction | +5.3 [+3.3, +7.2] |
| both: twice the keypoints and the correction | +9.6 [+6.9, +12.3] |

Guided rematching added matches but lowered their precision, and was dropped (-0.6 [-1.5, +0.5] on top of detecting again). Describing again alone does little because only about
41% of shared keypoints have a counterpart within 3 px in the other photo: the detector is the limit under slant, not the descriptor.
The fourth row is `DashPairMatcher(views=True)`. Its settings were fixed before any benchmark pair was scored, and nothing was changed afterwards.

**Held-out result: a small gain indoors, next to nothing outdoors.** All 1500 pairs of each set, mean over 3 match orders. The estimator settings are those round thirteen found best for plain DASH.

| AUC@5 | plain | twice the keypoints | viewpoint correction | correction minus plain | correction minus twice the keypoints |
|---|---|---|---|---|---|
| ScanNet, 4096, PoseLib | 16.2 | 16.5 | **17.5** | +1.3 [+0.6, +1.9] | +1.0 [+0.2, +1.7] |
| MegaDepth, 8192, PoseLib | 65.5 | 65.5 | 66.0 | +0.5 [+0.1, +1.0] | +0.5 [-0.1, +1.2] |
| MegaDepth, 8192, MAGSAC++ | 61.0 | 61.0 | 60.3 | -0.6 [-1.2, +0.0] | -0.7 [-1.4, +0.1] |

- Outdoors the sign depends on the estimator, so read it as no gain.
- The tuning gain did not carry over. The tuning pairs are harder (19% had fewer than 8 matches) and had fewer keypoints; which of the two matters was not tested.
- Indoors DASH is still behind XFeat + LighterGlue (20.0, round thirteen).
- It takes about twice as long: 802 against 380 ms per pair on MegaDepth, 470 against 182 ms on ScanNet (one thread, two pairs at a time). **It is off by default.**
- An earlier synthetic estimate (246 to 1221 correct matches at a 2x slant) compared against the ratio test. AdaLAM alone already reaches 563 on such images.

Report: `results/views_report.md`.

## Round fifteen: a test on photos that informed nothing

Rules, methods and the main comparison were committed before any test score existed (`docs/imc_protocol.md`, commit 395eef7; amendment d81ea4c; settings chosen on validation photos afd2eb1). The test sets were scored once.
Data: Image Matching Challenge 2021, 200 pairs per scene. Main test: PhotoTourism, 9 landmarks. Also PragueParks, 3 scenes from phone video.

| AUC@5 / 10 / 20 | PhotoTourism, 1800 pairs | PragueParks, 600 pairs | time per pair |
|---|---|---|---|
| DASH upright 8192 + AdaLAM | 62.5 / 75.0 / 83.5 | 63.4 / 75.5 / 83.0 | 0.45 s |
| DASH 3D-trained 2048 + AdaLAM | 57.3 / 70.2 / 79.3 | 52.5 / 65.5 / 74.3 | 0.11 s |
| RootSIFT, ratio test | 39.8 / 52.9 / 64.6 | 50.9 / 63.0 / 71.9 | 0.26 s |
| ALIKED 2048, ratio test | 59.7 / 72.6 / 81.9 | 59.2 / 71.4 / 79.4 | 4.9 s |
| XFeat sparse | 42.8 / 56.5 / 68.5 | 47.9 / 59.8 / 68.9 | 0.31 s |
| XFeat* | 50.4 / 64.3 / 75.3 | 58.3 / 71.1 / 80.0 | 1.4 s |
| XFeat + LighterGlue | 59.6 / 72.4 / 81.8 | 62.6 / 75.9 / 84.6 | 1.7 s |
| **ALIKED 2048 + LightGlue** | **67.2 / 79.0 / 87.3** | **69.3 / 81.2 / 88.7** | 4.9 s |

Times: 2 CPU cores, PhotoTourism settings, two photos plus matching, median of 10 pairs, without pose estimation.

DASH (8192) minus the others, AUC@5, interval over pairs and then over whole scenes:

| | PhotoTourism | PragueParks |
|---|---|---|
| ALIKED + LightGlue | -4.7 [-5.9, -3.5], [-9.7, -0.2] | -5.9 [-8.0, -3.8], [-8.2, -2.2] |
| XFeat + LighterGlue | +2.9 [+1.6, +4.0], [-1.1, +6.8] | +0.8 [-1.3, +2.9], [-3.6, +7.4] |
| ALIKED, ratio test | +2.7 [+1.6, +3.9], [-0.2, +6.0] | +4.2 [+2.4, +6.2], [+2.0, +8.1] |
| XFeat* | +12.1 [+10.7, +13.5], [+8.6, +15.9] | +5.2 [+3.2, +7.2], [+1.8, +11.3] |

By the rules:

1. **DASH against ALIKED + LightGlue: worse.** The tie on MegaDepth-1500 (round thirteen) does not carry over. MegaDepth-1500 informed DASH's design, so this is the result to trust.
2. **DASH against the best XFeat variant: better** on PhotoTourism over pairs. Over whole scenes the interval includes 0, so it may not hold for other landmarks. On PragueParks the two are not separable.

- What does hold: DASH beats every other method here that does not use a learned matcher. Against plain ALIKED on PhotoTourism that is sure over pairs, not quite over scenes.
- It is about 11 times faster than ALIKED + LightGlue on this CPU, and 3.7 times faster than XFeat + LighterGlue. A GPU would change these ratios.
- Weakest scene against ALIKED + LightGlue: Piazza San Marco (58.1 against 78.3). DASH leads on Mount Rushmore, Lincoln Memorial and Milan Cathedral. Not examined further, and nothing was changed after seeing this.

### Second look: viewpoint correction on the same photos

Viewpoint correction (round fourteen) was scored here once, after the results above were known. Its settings came from MegaDepth scenes and were not touched; the question and the pass rule were committed first (`docs/imc_protocol.md`, commit 9e71f07).
This is a second use of the test set, so weaker evidence than the first. Three match orders; intervals over pairs, then over whole scenes.

| AUC@5 | PhotoTourism | PragueParks |
|---|---|---|
| DASH + AdaLAM (same run) | 62.6 | 63.5 |
| twice the keypoints | 64.9 | 65.9 |
| **viewpoint correction** | **66.0** | **66.5** |
| ALIKED + LightGlue (first look) | 67.2 | 69.3 |
| correction minus plain DASH | +3.4 [+2.7, +4.2], [+0.7, +6.8] | +3.0 [+1.9, +4.3], [+1.3, +4.8] |
| correction minus twice the keypoints | +1.1 [+0.4, +1.9], [-0.8, +3.0] | +0.7 [-0.5, +1.9], [-1.9, +2.2] |
| correction minus ALIKED + LightGlue | -1.2 [-2.1, -0.2], [-3.9, +1.3] | -2.8 [-4.6, -1.0], [-4.3, -0.6] |

- **It passes the rule: a gain on both sets**, unlike MegaDepth-1500 (+0.5) in round fourteen. DASH is still behind ALIKED + LightGlue.
- Much of it is one scene: Piazza San Marco goes from 58.2 to 73.5 (ALIKED + LightGlue 78.3). Without that scene the gain is +1.9 [+1.3, +2.6] (that split was chosen after seeing the table).
- Simply doubling the keypoints gives about two thirds of the gain. The lead of the correction over that is not sure across scenes, and is +0.4 [-0.3, +1.2] without San Marco.
- It takes about 2.5 times as long: median 0.69 against 0.27 s per pair, slowest 1.68 s (2 cores, 10 PhotoTourism pairs, whole matcher call; the table above timed the parts separately, so compare the ratio only).
- Both together (twice the keypoints and the correction) were best on the tuning pairs of round fourteen and were not scored here: choosing by test score is what the rules forbid.

Reports: `results/imc_pt_views_report.md`, `results/imc_pp_views_report.md`.

## Round sixteen: a second test on unseen photos (ETH3D), two missing baselines, and what each part contributes

Rules: `docs/eth3d_protocol.md`, committed (d95c546) before any method ran on these photos. One amendment (106852a), made after seeing tuning scores and before any test score: the first pairs were too easy, so pairs now share
5 to 30% of their 3D points, and three more scenes went from test to tuning. Settings were chosen on 8 tuning scenes and committed before scoring. Test: 17 indoor and outdoor scenes, 1462 pairs, each scored once per method.
"Both" is viewpoint correction plus twice the keypoints. Intervals: over pairs, then over whole scenes.

| method | AUC@5 / 10 / 20 | "both" minus it, AUC@5 | time per pair |
|---|---|---|---|
| **DASH, both** | **89.4 / 92.9 / 94.9** | | 0.49 s |
| DASH, viewpoint correction | 88.3 / 92.1 / 94.4 | +1.1 [+0.6, +1.6], [+0.5, +1.8] | 0.49 s |
| DASH, twice the keypoints | 87.3 / 91.5 / 94.1 | +2.1 [+1.5, +2.7], [+1.5, +2.7] | 0.25 s |
| ALIKED 2048 + LightGlue | 86.2 / 90.6 / 93.4 | +3.2 [+2.0, +4.3], [+1.0, +6.0] | 8.4 s |
| DASH + AdaLAM | 84.9 / 89.5 / 92.5 | +4.5 [+3.7, +5.4], [+3.6, +5.7] | 0.21 s |
| DSP-SIFT, ratio test | 79.8 / 85.2 / 89.0 | +9.5 [+8.1, +10.9], [+5.9, +13.2] | 4.9 s |
| RootSIFT, ratio test | 77.5 / 83.0 / 87.0 | +11.9 [+10.4, +13.4], [+8.2, +15.6] | 0.67 s |
| ALIKED 2048, ratio test | 75.9 / 81.4 / 85.2 | +13.5 [+12.0, +15.0], [+9.4, +19.3] | |
| XFeat 4096 + LighterGlue | 73.0 / 79.9 / 84.9 | +16.4 [+14.9, +17.9], [+13.5, +19.8] | |
| ORB, ratio test | 37.7 / 46.2 / 54.1 | +51.7 [+49.8, +53.7], [+45.5, +59.0] | 0.32 s |

Times: median of 11 pairs, 2 CPU cores, two photos plus matching, without pose estimation. The slowest pair took "both" 1.1 s. DSP-SIFT, RootSIFT and ORB were timed later on the same pairs, with one photo per core, which is their faster way; DASH took 0.24 and "both" 0.55 s in that run. COLMAP's DSP-SIFT runs on the CPU here, with its default settings. On a GPU this ratio would differ, probably in favour of ALIKED + LightGlue; it was not measured.

By the rules: "both" beats viewpoint correction alone, and beats ALIKED + LightGlue as set up in this project (2048 keypoints).

**That second result is weaker than it looks.** These checks were added after seeing it, to try to break it:

| check | both | ALIKED 2048 + LightGlue | difference |
|---|---|---|---|
| all pairs | 89.4 | 86.2 | +3.2 [+2.0, +4.3], [+1.0, +6.0] |
| without Courtyard, the scene that helps most | 89.3 | 87.2 | +2.0 [+1.0, +3.1], [+0.7, +3.4] |
| only the 6 scenes in which no pair was dropped for a turned camera (530 pairs) | 91.6 | 90.1 | +1.5 [+0.1, +3.1], [+0.3, +3.1] |
| **ALIKED with 4096 keypoints**, every fourth pair (366) | 89.0 | **86.9** | +2.1 [-0.2, +4.4], [-1.2, +5.2] |
| the same, in those 6 scenes (133 pairs) | 89.5 | **89.8** | -0.3 |

- **Keypoints matter.** DASH may use 16384. Given 4096, ALIKED + LightGlue is not separable from it on these pairs, and takes 17.8 s per pair. More than 4096 was not tried.
- **Some photos were taken with the camera on its side.** The rules drop pairs turned against each other, but keep pairs in which both photos lie on their side, as in Observatory. ALIKED and LightGlue were trained on upright photos, so this may cost them some points.
- So the fair summary is: **on these photos DASH with both additions is at least level with ALIKED + LightGlue, at about a seventeenth of its CPU time.** It is not shown to be more accurate in general. On landmarks (round fifteen), viewpoint correction alone was still 1.2 behind; "both" was not scored there.
- ETH3D's 3D points, which decide which pairs are drawn, were found with SIFT. That may favour SIFT-like detectors, DASH included.
- 0.5 px was the lowest threshold tried and was chosen for several rows, so those might gain a little from a lower one.

**What each part contributes** (8192 keypoints unless stated; differences over pairs, then over scenes):

| | AUC@5 | change |
|---|---|---|
| 1. RootSIFT upright, ratio test | 71.0 | |
| 2. AdaLAM in place of the ratio test | 71.0 | 0.0 [-1.1, +1.1], [-2.0, +2.0] |
| 3. DASH's detector in place of SIFT's | 80.0 | **+9.0** [+7.7, +10.4], [+6.3, +12.5] |
| 4. DASH's descriptor in place of RootSIFT = DASH | 85.3 | **+5.3** [+4.3, +6.4], [+4.0, +6.6] |
| DASH, a ratio test in place of AdaLAM | 85.4 | +0.1 [-0.8, +1.0], [-1.0, +1.2] |
| DASH, an orientation per keypoint in place of upright | 85.5 | +0.2 [-0.9, +1.2], [-1.4, +1.7] |
| DASH, 2048 keypoints | 65.9 | **-19.4** [-21.1, -17.7], [-24.9, -15.0] |
| DASH, 16384 keypoints | 87.3 | +2.4 [+1.6, +3.1], [+1.2, +3.7] |
| DASH, viewpoint correction | 88.3 | +3.4 [+2.6, +4.2], [+2.7, +4.2] |

- The detector and the descriptor carry the gain over SIFT, and the large keypoint budget carries even more. With 2048 keypoints DASH falls behind RootSIFT with 8192, and behind ALIKED with 2048.
- **AdaLAM adds nothing here** once the ratio test may choose its ratio. On MegaDepth-1500 it added 2.8 (round ten). Neither does assuming upright photos.
- Step 1 is below plain RootSIFT (77.5): dropping SIFT's orientations hurts SIFT, although not DASH.

Reports: `results/eth3d_report.md`, `results/eth3d_choices.json`, `results/eth3d_test_aliked4096.json`.

## Speed: matching 8-bit descriptors as 8-bit numbers

DASH stores 8-bit descriptors but matched them as 32-bit floats. `native/match_i8.cpp` uses the processor's 8-bit dot products instead: AVX-512 VNNI, AVX-VNNI, or ARM SDOT
(all Apple silicon), chosen when the program runs. Other processors keep the float matcher: AVX2 alone needs as many instructions for signed 8-bit products as for floats.
All arithmetic is whole numbers, so **the matches are identical**, and no accuracy result in this file changes.

Mean time per pair, MegaDepth-1500 pairs, 8192 upright keypoints, AdaLAM. Intel: 20 pairs, 2-core Xeon at 2.1 GHz, best of 3, mean of 2 runs. Apple: 5 pairs, 4 threads, in a Linux virtual machine on an Apple silicon Mac.

| | matching, 1 thread | whole pair, 1 thread | whole pair, 2 threads | with viewpoint correction, 1 thread |
|---|---|---|---|---|
| Intel, before | 72 ms | 385 ms | 219 ms | 772 ms |
| Intel, AVX-VNNI | 38 ms | 324 ms | 202 ms | 648 ms |
| Intel, AVX-512 VNNI | 21 ms | 318 ms | 184 ms | 567 ms |

| | matching, 4 threads | whole pair, 4 threads | with viewpoint correction, 4 threads | whole pair at 2048 keypoints |
|---|---|---|---|---|
| Apple, before | 38 ms | 248 ms | 460 ms | 120 ms |
| Apple, SDOT | 15 ms | 218 ms | 388 ms | 118 ms |

`tests/test_match_i8.py` checks equality with the float matcher for every kernel the processor has. `core.match_kernels()` lists the kernels, `core.use_match_kernel(name)` picks one.

## DASH without OpenCV

DASH is now a package of its own, `dashcv`, and needs only NumPy. It used OpenCV for four small operations (blur, neighbourhood maximum, filter, warp), which are now in `src/dashcv/filters.py`
and `native/filters.cpp`. Only viewpoint correction and the Python version used them, so results of the plain C++ version cannot change.
Viewpoint correction on every fourth ETH3D test pair (366), AUC@5 at 1 px: 87.51 without OpenCV, 87.48 with it, difference 0.03 [-0.18, 0.34]. The squeezed photos differ by at most one gray level.
Median time per pair 0.67 against 0.69 s (2 threads). The scores above were made with OpenCV 5.0 and stand. Paths and names in older rounds were updated: `ssbench.dash` is now `dashcv`.

## DASH on a GPU

`src/dashcv/gpu.py` runs the whole pair matcher on a graphics processor through PyTorch: pyramid, detector, orientations, 8-bit descriptors, learned scorer, rotation vote, matching, AdaLAM and
viewpoint correction. Use `DashPairMatcher(backend="gpu")`; `device="cuda:1"` and so on picks a device. It is never chosen by itself, and it raises an error when there is no GPU.

**It gives the same accuracy as the C++ version and is 2.6 to 5 times faster on the three NVIDIA GPUs tried, but at most slightly faster on an Apple M1.** Milliseconds per pair, median over 20 MegaDepth-1500 pairs,
long side 1600 px, best of 3. NVIDIA GPUs rented at Modal (`scripts/modal_gpu.py`), C++ on 8 processor cores of the same machine / GPU (`results/gpu_timing_{t4,a10,a100}.json`). The machines have
different processors, so compare within a column:

| | T4 | A10 | A100 |
|---|---|---|---|
| 2048 upright keypoints | 63 / 24 | 43 / 12 | 60 / 14 |
| 8192 upright keypoints | 96 / 36 | 69 / 17 | 85 / 18 |
| 8192 keypoints, any rotation | 113 / 43 | 82 / 21 | 110 / 23 |
| 2048 keypoints, learned scorer | 94 / 32 | 69 / 15 | 80 / 16 |
| 8192 keypoints, viewpoint correction | 205 / 75 | 153 / 36 | 192 / 37 |

The A100 gains nothing over the A10: on both, the five main stages take 2 to 4 ms each, and starting the work on the GPU costs about as much as doing it.

Apple M1, 20 other pairs of the benchmark (`results/gpu_timing_m1*.json`):

| | C++, 4 threads | C++, 8 threads | GPU |
|---|---|---|---|
| 2048 upright keypoints | 54 | 47 | 42 |
| 8192 upright keypoints | 108 | 88 | 78 |
| 8192 keypoints, any rotation | 126 | 102 | 99 |
| 2048 keypoints, learned scorer | 81 | 70 | 67 |
| 8192 keypoints, viewpoint correction | 224 | 185 | 186 |

The M1 has the smallest GPU of Apple's M chips.

What it took (8192 upright keypoints):

- On the M1, plain PyTorch operations needed 511 ms, five times the C++ version, because every small step is its own pass over the pyramid's memory. `dash.metal` does each heavy stage in one or two passes: 92 ms at first, 78 now.
- The same file runs on NVIDIA GPUs: `cuda.py` translates it and compiles it when first used (about a second), with the compiler that comes with PyTorch. Plain operations against kernels: T4 145 / 36 ms, A10 81 / 17,
  A100 58 / 18 (`results/gpu_timing_*_plain.json`). Without that compiler, a warning says that the plain operations are used. `SSBENCH_KERNELS=0` asks for them.
- Comparing in blocks of 8 made the search for the best match in a row 2.5 times faster on the M1 (6.0 to 2.5 ms per 4412 x 4974 products), with identical results.
- AdaLAM came last. In PyTorch operations it took 6.8 ms per pair on an A10. A first set of kernels took 15.7: a pair has only a few dozen seeds, so one thread per seed, each walking all 8192 matches, left the GPU
  idle. With one thread per seed and match, and PyTorch's sort, it takes 3.5 ms. On 40 real pairs it keeps 58,215 of the 58,215 matches that the C++ version keeps, and one more. On the M1 it gains 3 ms at 8192 keypoints
  over running AdaLAM in C++, and loses 1 ms at 2048.
- One stage is faster on the processor and runs there on Apple chips: the photo compression of viewpoint correction, in OpenCV (3 to 6 ms against 18).
- Dropped after timing on the M1: descriptor histograms in on-chip threadgroup memory (4 times slower) and sampling without a buffer (1.7 times slower).

**8-bit descriptors** are stored and moved as 8-bit numbers. PyTorch has no 8-bit matrix product for GPUs, so the dot products use 32-bit floats. Every sum is a whole number below 2^24, which these hold
exactly, so for the same descriptors the nearest neighbours equal those of `native/match_i8.cpp`, ties included (tested, on the M1 and the NVIDIA GPUs too). Keypoints and descriptors agree with the C++ version closely, not bit for bit.

Pose accuracy on random MegaDepth-1500 pairs, 1600 px, 8192 upright keypoints, AdaLAM, PoseLib at 2.5 px, mean over 5 match orders. The CUDA row ran on an A10. The others ran on a CPU: the PyTorch operations on its CPU device, the Metal
kernels compiled as C++ (`tests/metal_shim.py`). On the M1 itself, 99.7% of the matches of the 20 timed pairs were those of the C++ version.

| | pairs | AUC@5 / 10 / 20, C++ | AUC@5 / 10 / 20, GPU version | difference at 5 [95%] | matches in common |
|---|---|---|---|---|---|
| PyTorch operations | 200 | 67.7 / 81.5 / 90.4 | 68.2 / 81.8 / 90.6 | +0.5 [-0.1, +1.1] | 99.6% |
| CUDA kernels | 200 | 67.8 / 81.5 / 90.5 | 67.9 / 81.6 / 90.5 | +0.1 [-0.4, +0.6] | 99.7% |
| Metal kernels | 200 | 67.7 / 81.5 / 90.4 | 67.4 / 81.3 / 90.4 | -0.3 [-0.7, +0.2] | 99.7% |
| PyTorch operations, viewpoint correction | 60 | 58.9 / 72.2 / 83.0 | 59.2 / 72.2 / 82.9 | +0.3 [-1.0, +1.6] | 96.3% |

The last row uses other pairs. No difference is separable from zero.

```
PYTHONPATH=src python scripts/time_gpu.py --root <dir> --out results/gpu_timing.json
python scripts/modal_gpu.py photos <dir> && modal run scripts/modal_gpu.py      # T4, A10 and A100 at Modal
PYTHONPATH=src python scripts/check_gpu_accuracy.py --root <dir> --pairs 200 --out results/gpu_accuracy.json      # --views --pairs 60 for the last row; --device cpu without a GPU
```

## Round seventeen: match growing and saddle points

Two additions that learn nothing from data and need no GPU. Both are off by default.

- **`grow=True`, match growing.** AdaLAM leaves matches and, for each neighbourhood, an affine map from photo to photo. Least-squares patch alignment (Lucas-Kanade, inverse compositional, affine) first moves every match to where the
  patch around it fits best. Then up to 2000 keypoints per photo that have no match are looked for where their nearest match predicts them, and kept if the patches correlate by more than 0.8. New matches predict others in a second
  round. No descriptors are compared. Growing matches from seeds is an old idea (Lhuillier and Quan 2002; Čech, Matas and Perďoch 2008).
- **`saddles=True`, saddle points.** Where a photo has fewer blobs than the keypoint budget allows, saddle points of the brightness fill the rest.

A grown match pairs a keypoint of one photo with a computed place in the other, where usually no keypoint is. For the pose of two photos that does not matter. Software that links matches over many photos by keypoint number
(structure from motion) would first have to merge such points.

### Tuning, and a first result that did not hold at benchmark size

The ideas were tried on 400 pairs from 8 MegaDepth scenes outside every benchmark and on 360 pairs from 6 TUM RGB-D indoor sequences, at the photos' own size (about 900 px, 640 px indoors), with prototypes and PoseLib.
AUC@5 minus plain DASH + AdaLAM:

| idea | outdoors (plain: 44.4) | indoors (plain: 26.3) |
|---|---|---|
| align the matches, add none | +2.3 [+0.8, +3.7] | +1.9 [+0.5, +3.3] |
| align and grow, no limit | +5.0 [+3.0, +6.6] | +5.3 [+3.7, +7.2] |
| saddle points, 1.5 times the budget | +4.5 [+2.2, +6.5] | +2.1 [+0.7, +3.7] |
| both | +7.7 [+5.2, +10.0] | +7.6 [+5.7, +9.7] |
| both and viewpoint correction | +10.1 [+7.5, +12.5] | +10.0 [+8.0, +12.2] |
| control: twice the keypoints | -0.4 [-1.6, +0.6] | +0.2 [-1.0, +1.4] |
| photos doubled in size first | +2.6 [+0.1, +4.7] | +1.0 [-0.4, +2.6] |
| no gain: square root of the brightness, local contrast equalisation, division by local contrast, larger or compressed patches, a power on the descriptor, half the detection threshold | -2.9 to +0.5 | -1.9 to +1.1 |

On 10 more MegaDepth scenes, looked at once with frozen settings, both together gave +12.2 [+9.7, +15.1] and did better in all 10.

**That gain depends on the size of the photos.** At 900 px DASH finds 6,300 blobs on average and fills its budget of 8192 in 6% of the pairs, so a larger budget changes nothing and saddle points are the only way to more keypoints.
At the benchmarks' 1600 px, blobs fill the budget in 88 to 99% of the pairs, and simply doubling it is a strong alternative. The finished code on the same 400 pairs, PoseLib at 1 px, AUC@5 and difference from plain:

| | own size, about 900 px | enlarged to 1600 px |
|---|---|---|
| plain, up to 8192 keypoints | 45.5 | 47.7 |
| up to twice the keypoints | 45.5, +0.0 [-0.8, +0.8] | 51.6, +3.9 [+2.2, +5.9] |
| the same with saddle points | 49.9, +4.4 [+2.6, +6.2] | 51.7, +4.0 [+2.2, +5.9] |
| the same with saddle points and growing | **52.3**, +6.7 [+4.6, +8.7] | **53.5**, +5.8 [+3.5, +7.9] |

So the design changed before scoring. Blobs come first and saddle points only fill what is left (sharing a full budget between them cost 2.1 points [-4.2, -0.1]), and the test compares methods with equal budgets.
The limit of 2000 costs little (-0.9 [-2.5, +0.4] at 1600 px; +0.3 [-0.4, +1.5] on the challenge's PragueParks validation photos) and keeps growing fast.

One detail mattered: DASH's pyramid starts at a blur of 1 px. With patches from the pyramid alone, growing lost 1.4 points [-2.4, -0.4] at 900 px. Fine patches are now taken from the photo itself.

### Held-out results

Question, pass rule and settings were committed first (`docs/imc_protocol.md`, third look, commit 96c529f), then every set was scored once. The "both" row was added afterwards: viewpoint correction with twice the keypoints is DASH's best
setting so far (round sixteen), and without it one cannot tell what the new options add to that. It is a baseline and decided nothing. AUC@5, PoseLib unless noted, mean over 3 match orders:

| | PhotoTourism, 1800 pairs | PragueParks, 600 | MegaDepth, 1500 | MegaDepth, MAGSAC++ | ScanNet, 1500 | time per pair, 1 / 2 threads |
|---|---|---|---|---|---|---|
| plain DASH, 8192 keypoints (ScanNet 4096) | 62.6 | 63.5 | 65.5 | 61.0 | 16.2 | 0.36 / 0.23 s |
| growing | 64.4 | 65.1 | 66.1 | 59.8 | 16.8 | 0.50 / 0.32 s |
| viewpoint correction | 66.0 | 66.5 | 66.0 | 60.3 | 17.5 | 0.75 / 0.50 s |
| twice the keypoints | 64.9 | 65.9 | 65.5 | 61.0 | 16.5 | 0.55 / 0.34 s |
| twice, saddle points | 65.1 | 65.6 | 65.3 | 60.9 | 17.1 | 0.62 / 0.38 s |
| **twice, saddle points, growing** | 66.4 | 66.3 | 66.1 | 59.8 | 17.7 | 0.83 / 0.52 s |
| both: twice, viewpoint correction | 67.6 | 68.5 | 66.0 | 60.3 | 17.5 | 1.21 / 0.79 s |
| **everything: both, saddle points, growing** | **68.7** | 68.5 | **66.6** | 60.3 | 19.1 | 1.76 / 1.16 s |
| ALIKED 2048 + LightGlue (stored) | 67.2 | **69.3** | 65.8 | **63.1** | | |
| XFeat 4096 + LighterGlue (stored) | 59.6 | 62.6 | 59.1 | 54.5 | **20.0** | |

Times: 12 MegaDepth-1500 pairs, best of 3, nothing else running, without pose estimation (`results/grow_timing.json`).

**Main question: twice the keypoints with saddle points and growing, minus twice the keypoints alone.**

| | over pairs | over whole scenes | by the rule |
|---|---|---|---|
| **PhotoTourism (main set)** | **+1.6 [+1.0, +2.2]** | +0.8 to +2.4 | **gain** |
| PragueParks | +0.4 [-0.2, +1.1] | -0.4 to +1.7 | undecided |
| MegaDepth | +0.7 [+0.1, +1.3] with PoseLib, -1.2 [-2.0, -0.4] with MAGSAC++ | (two scenes) | no gain: the estimators disagree |
| ScanNet | +1.2 [+0.5, +2.0] | +0.4 to +2.1 | gain |

Secondary questions:

- **Growing at the usual budget** minus plain DASH: PhotoTourism +1.8 [+1.2, +2.4], PragueParks +1.6 [+0.8, +2.6], ScanNet +0.6 [-0.1, +1.4], MegaDepth +0.6 [-0.1, +1.4] with PoseLib and -1.2 [-2.1, -0.3] with MAGSAC++.
- **Saddle points alone** minus twice the keypoints: PhotoTourism +0.3 [+0.0, +0.5], PragueParks -0.2 [-0.7, +0.3], MegaDepth -0.2 [-0.4, +0.2], ScanNet +0.6 [+0.1, +1.0]. Next to nothing, because blobs fill most of the budget at these sizes.
- **Everything minus "both"**, so what the two options add to DASH's best setting: PhotoTourism +1.0 [+0.5, +1.6] (+0.5 to +1.6 over whole scenes), PragueParks -0.0 [-0.7, +0.8], MegaDepth +0.6 [+0.1, +1.2] with PoseLib and
  +0.0 [-0.8, +0.9] with MAGSAC++, ScanNet +1.6 [+0.9, +2.3] (+0.9 to +2.4). It takes about 1.5 times as long. On the tuning pairs at 900 px it was +4.7 [+3.0, +6.6].
- **Everything minus ALIKED + LightGlue**: PhotoTourism +1.5 [+0.7, +2.4] (-0.8 to +4.1 over whole scenes), PragueParks -0.9 [-2.6, +1.0], MegaDepth +0.8 [-0.1, +1.8] with PoseLib and -2.8 [-3.7, -1.8] with MAGSAC++.
  "Both" alone: +0.4 [-0.5, +1.4], -0.9 [-2.5, +0.9], +0.2 [-0.8, +1.2] and -2.8 [-3.7, -1.7]. On ScanNet, minus XFeat + LighterGlue: everything -0.8 [-1.9, +0.2], "both" -2.4 [-3.5, -1.3].

How to read this:

- **Growing is a real but small gain, and only with PoseLib.** With OpenCV's MAGSAC++ it does not pay: a loss on MegaDepth-1500, and on the tuning pairs no gain at any threshold from 0.125 to 2 px (-2.1 to -0.1 points). Why was not examined.
  PoseLib is also the better estimator for every DASH variant here.
- **At its best DASH is about level with ALIKED + LightGlue outdoors when PoseLib estimates the pose**, as in round sixteen. Most of the way there is viewpoint correction and twice the keypoints, not this round. DASH may use 16384 keypoints,
  ALIKED had 2048, and round sixteen found that ALIKED + LightGlue gains from 4096. This was the third look at the challenge's photos, and part of the lead is one scene, Piazza San Marco (58.2 plain, 77.4 with everything).
- The gain is smaller than on the tuning pairs, as in round fourteen.
- On small photos the two options helped most (tuning pairs, about 900 px on the long side), and the pose threshold should be tight there: growing on top of saddle points brought +2.3 [+0.9, +3.7] at 1 px and +0.7 [-0.8, +2.3] at 2.5 px.
- The scores were made before DASH dropped OpenCV. Without viewpoint correction the present code gives them again exactly (120 of 120 checked). With it the number of matches changes by about 0.2%, and on the 400 tuning pairs
  AUC@5 by -0.25 [-0.70, +0.13]. The times above are those of the present code.
- About a third of the time for growing goes into a second AdaLAM run over the kept matches. Using the maps of the first run would save it. This was noticed after scoring, so it was left alone.

Report: `results/grow_report.md`.

## Round eighteen: DASH and the neural matchers on the same GPU

The speed comparisons so far were on 2 CPU cores, where neural networks are at their worst. Here every method runs on the same rented GPU (`scripts/gpu_head_to_head.py`, plan in `docs/eth3d_protocol.md`, committed before scoring).
Times: median over 21 ETH3D pairs at 1600 px, best of 3 runs, photos and matches in the computer's memory, pose estimation not included. The neural methods get both photos in one batch. "Fast" is LightGlue with 16-bit floats, early
stopping and point pruning. Accuracy: all 1462 test pairs, scored on the A10. This is the third look at these photos; nothing in DASH was chosen on them.

| | T4 | A10 | A100 | AUC@5 |
|---|---|---|---|---|
| DASH | 34 ms | 17 ms | 17 ms | 85.1 |
| DASH, viewpoint correction, 16384 keypoints | 142 | 81 | 87 | 89.5 |
| DASH, everything on (saddle points and growing as well) | 354 | 233 | 199 | **91.6** |
| ALIKED 2048 + LightGlue / fast | 214 / 183 | 97 / 90 | 51 / 55 | 86.2 / 86.2 |
| ALIKED 4096 + LightGlue / fast | 358 / 266 | 148 / 117 | 70 / 64 | 88.4 / 88.5 |
| ALIKED 8192 + LightGlue / fast | 591 / 334 | 224 / 134 | 103 / 67 | 89.3 / 89.4 |
| ALIKED 2048 + LightGlue, authors' package, fast | 170 | 88 | 58 | |
| ALIKED 4096 + LightGlue, authors' package, fast | 201 | 97 | 62 | |
| XFeat 4096 + LighterGlue | 71 | 39 | 52 | 73.2 |
| XFeat 4096, nearest neighbours | 43 | 26 | 36 | 49.0 |

- **The large speed lead is a CPU result.** On 2 cores DASH was about 17 to 40 times faster than ALIKED + LightGlue. On a GPU plain DASH is 3 to 6 times faster at about equal accuracy (-1.1 [-2.3, +0.2] against ALIKED 2048), and at
  high accuracy the lead is gone or reversed: viewpoint correction against ALIKED 8192 fast (89.5 and 89.4) takes 0.4 times as long on a T4, 0.6 times on an A10, and 1.3 times on an A100.
- **Round sixteen's lead over ALIKED + LightGlue came from ALIKED's 2048 keypoints.** With 4096 the difference is +1.0 [-0.1, +2.1] over pairs, with 8192 +0.1 [-1.0, +1.1]: level. The check row repeats round sixteen (86.2).
- **"Everything on" is the most accurate setting measured here**, +2.1 [+1.1, +3.1] over pairs and [+0.2, +4.5] over scenes ahead of ALIKED 8192 fast. The plan had it scored for information only, and it is the slowest or among the slowest on
  every GPU: 1.7 times ALIKED 8192 fast on the A10, 3 times on the A100.
- LightGlue was trained with up to 2048 keypoints; that more keypoints help it here is a property of these large photos and need not hold elsewhere.
- DASH gains nothing from an A100 over an A10: part of its work stays on the processor or in small steps. The rented machines have different processors, so times of one column should not be compared with those of another.
- Not tried: `torch.compile`, TensorRT, many pairs in one batch, processing photos once and matching each with many others. The last two would favour the neural methods or both; one photo pair at a time is the case measured. The authors'
  package was timed only, and it returned fewer matches at 4096 keypoints than kornia's (554 against 701), so kornia's accuracy may not carry over to it.

Cost: 1.34 dollars. Report: `results/gpu_head_to_head_report.md`.

## Round nineteen: ideas from the classical literature, and a faster matcher

The question was whether SURF, KAZE, AKAZE, SIFT's descendants and other methods without a neural network hold anything that would make DASH more accurate or faster. DASH already uses SURF's two main ideas: the Hessian blob detector, and
comparing dark blobs only with dark ones. **For accuracy the answer is no. For speed it is yes: `fast=True`.**

**The ideas and settings were judged on tuning photos only**: 400 MegaDepth pairs (about 900 px), 360 indoor TUM pairs, and the image matching challenge's validation photos (PhotoTourism at 1600 px, PragueParks at 1024 px). `fast=True` was then scored once on the test sets (below).

### Accuracy: nothing to keep

Prototypes, AUC@5 with PoseLib, minus plain DASH + AdaLAM on the same photos. The first six rows use every second MegaDepth pair.

| idea | change |
|---|---|
| AKAZE as published (upright), in DASH's matcher | -16.1 [-19.8, -12.4] |
| AKAZE keypoints with DASH's descriptor | -5.8 [-9.0, -2.7] |
| KAZE keypoints with DASH's descriptor: half as many correct matches again, but placed less exactly | -3.2 [-6.1, -0.6] |
| BEBLID, a boosted binary descriptor (512 bits), on DASH's keypoints | -11.0 [-14.8, -7.3] |
| descriptors averaged over 5 patch sizes (domain-size pooling, DSP-SIFT), five times the work | +1.1 [-1.1, +3.5] |
| color next to the descriptor | +0.3 [-1.3, +2.0] |
| projection trained again so that the true match beats the hardest wrong one (as in HashSIFT), five variants | outdoors +0.9 to +2.2, best +2.2 [+0.5, +3.8]; indoors -0.2 [-1.6, +1.1] |
| similarities corrected for keypoints that resemble everything (contextual dissimilarity, local scaling) | +2.3 [+0.5, +3.9] at 900 px, but +0.4 [-0.5, +1.4] indoors, +0.1 [-1.0, +1.1] at 1600 px, +0.2 [-0.8, +1.2] with twice the keypoints and saddle points |
| 5000 RANSAC rounds instead of at most 1000 | -0.2 outdoors, +0.2 indoors |

DASH and KAZE keypoints together, with growing, beat DASH with growing by +2.6 [+0.1, +5.2], but KAZE needs about a second per pair and saddle points give more for less.

### Speed: `fast=True`

Two changes, both on the CPU, both off by default. `DASH(fast=True)` uses the second, `DashPairMatcher(fast=True)` and `match(..., fast=True)` use what applies to them.

1. **Short lists** (`native/match_fast.cpp`). The signs of a descriptor's 128 numbers fit in 16 bytes and say much of what the numbers say (LDAHash, Strecha et al. 2012). For each keypoint, the signs are compared with those of all keypoints of the
   other photo, and only the 16 with the fewest differences, and all that tie with the last of them, are compared exactly. That is about 20 of 4000. A match is mutual if no other keypoint that had it on its list is nearer.
2. **The projection in 16-bit whole numbers** (`native/dash.cpp`). Describing costs more than matching: about 8 against 3 microseconds per keypoint at 8192 keypoints. A good part is the multiplication of 384 raw values by a 384 x 128 matrix. It now
   takes six keypoints at a time, in whole numbers. One descriptor number in 20 comes out one higher or lower, none by more. 8-bit numbers would save another 1.5 ms per photo, but change every third number by more than one.

Both give the same result on every processor and with any number of threads. The tests compare each instruction set with a NumPy version.

Accuracy of the finished code on tuning photos, with minus without `fast=True`, AdaLAM, 8192 keypoints (indoors 4096):

| | pairs | matches per pair | AUC@5 |
|---|---|---|---|
| MegaDepth, about 900 px | 400 | 350 to 349, correct ones 225.7 to 224.3 | -0.6 [-1.8, +0.6] |
| TUM, indoors | 360 | 206 to 208, correct ones 48.0 to 48.0 | +0.7 [-0.0, +1.5] |
| PhotoTourism validation, 1600 px | 400 | 1013 to 1010 | -0.2 [-0.5, +0.1] |
| PragueParks validation, 1024 px | 200 | 1395 to 1383 | -0.2 [-0.8, +0.2] |

With a ratio test in place of AdaLAM it finds slightly more matches (207 to 217 on MegaDepth, correct ones 137 to 141), because the mutual check is a little looser: +0.8 [-0.4, +2.0], indoors +0.4 [-0.3, +1.1].
Lists of 8 lose 2% of the correct matches and lists of 32 none, with no difference in AUC@5 that can be told from zero.

**Test sets, scored once.** The rule was committed first (`docs/imc_protocol.md`, fourth look, d20bad2): `fast=True` may become the default if the interval for plain DASH stays above -0.5 on PhotoTourism and above -1.0 elsewhere. With minus without, AUC@5:

| | plain DASH, 8192 keypoints (ScanNet 4096) | the rule | twice the keypoints |
|---|---|---|---|
| **PhotoTourism, 1800 pairs (main set)** | 62.6 to 62.2, -0.37 [-0.90, +0.16] | **not met** | +0.51 [+0.04, +0.96] |
| PragueParks, 600 | 63.5 to 64.3, +0.78 [+0.29, +1.32] | met | +0.15 [-0.59, +0.94] |
| MegaDepth, 1500, PoseLib | 65.5 to 65.6, +0.14 [-0.23, +0.55] | met | +0.12 [-0.27, +0.56] |
| MegaDepth, MAGSAC++ | 61.0 to 60.7, -0.30 [-1.01, +0.41] | **not met**, narrowly | -0.75 [-1.46, -0.07] |
| ScanNet, 1500 | 16.2 to 16.2, +0.01 [-0.45, +0.51] | met | -0.32 [-0.82, +0.25] |

**So it stays an option.** There is no consistent loss: the differences go both ways, and the number of matches changes by 1% at most. But a loss of up to 0.9 on the main set is not excluded. The margin of 0.5 was also set too tight:
the interval there is about 0.5 wide to each side, so even a method with no loss at all would have failed about half the time. That was noticed after scoring and changes nothing in the verdict. Report: `results/fast_report.md`.

Milliseconds per pair, 12 MegaDepth-1500 pairs at 1600 px, AdaLAM, 2-core Xeon at 2.1 GHz, best of 3. The same processor was limited to the instructions of the other two kinds:

| 1 thread | matching, 8192 keypoints | whole pair, 8192 | matching, 16384 | whole pair, 16384 |
|---|---|---|---|---|
| AVX-512 | 24 to 12 | 348 to 287 | 71 to 30 | 535 to 420 |
| AVX-VNNI | 40 to 15 | 340 to 271 | 130 to 44 | 550 to 406 |
| AVX2 only | 108 to 17 | 430 to 289 | 412 to 58 | 830 to 460 |

With 2 threads: 192 to 164 and 299 to 227 (AVX-512). At 16384 keypoints with saddle points and growing, 814 to 660; with viewpoint correction as well, 1737 to 1394 (1 thread). Describing both photos takes 139 to 90 at 8192 keypoints.
`results/fast_timing.json` has the rest.

On an Apple silicon Mac (in a Linux virtual machine, 10 pairs at 1600 px, best of 2 to 4, all 10 pairs faster in every run; `results/fast_timing_mac.json`):

| | matching, 8192 keypoints | whole pair, 8192 | matching, 16384 | whole pair, 16384 |
|---|---|---|---|---|
| 1 thread | 70 to 17 | 704 to 537 | 241 to 53 | 1178 to 788 |
| 4 threads | 19 to 5 | 212 to 164 | 65 to 16 | 345 to 236 |

Dropped on the way:

- **Hash buckets** (cascade hashing, Cheng et al. 2014) lost 11 to 32% of the good nearest neighbours. There are only about 4000 keypoints of a kind in a photo, few enough to look at all.
- **Half the numbers** (64 of 128, as XFeat has): 8% fewer correct matches, AUC@5 -0.4 [-2.2, +1.4]. Not needed with short lists.

Measured, not built: **a look before matching**, for collections in which most pairs of photos do not overlap (preemptive matching, Wu 2013). Matching only the 2048 strongest keypoints takes 2.5 ms instead of 25 (900 px). Keeping pairs with at least 5
mutual matches at ratio 0.8 kept 97% of the pairs that give 30 matches or more, and 4% of pairs from different places (10 scenes that did not set the limit).


## Round twenty: AKAZE and SURF on ETH3D

Rules: `docs/eth3d_protocol.md` (fourth use), committed before either ran on these photos. Settings from the 8 tuning scenes; 1462 test pairs scored once. RootSIFT and ORB, scored again on the photos downloaded anew, gave their old
77.5 and 37.7 exactly. Times: median of 11 pairs, 2 CPU cores, features plus matching, all in one run (`results/classic_timing.json`).

| | AUC@5 / 10 / 20 | DASH minus it, AUC@5 | time per pair |
|---|---|---|---|
| DASH (8192, AdaLAM) | 85.3 / 89.8 / 92.8 | | 0.18 s |
| RootSIFT, ratio 0.8 | 77.5 / 83.0 / 87.0 | | 0.62 s |
| AKAZE, ratio 0.9 | 56.5 / 64.7 / 71.5 | +28.8 [+26.9, +30.6], [+25.0, +32.2] | 0.90 s |
| SURF (64 numbers), ratio 0.8 | 51.2 / 59.9 / 67.5 | +34.1 [+32.3, +35.9], [+30.9, +37.3] | 2.0 s |
| ORB, ratio 0.9 | 37.7 / 46.2 / 54.1 | | 0.30 s |

- SURF with 128 numbers was worse on the tuning scenes (37.2 against 45.7, mean of AUC@5, 10 and 20) and was not scored on the test.
- SURF's time includes a low detection threshold (10). At OpenCV's default (100) its features take 1.6 s for a pair. OpenCV's own binary matcher was slower than the one used here for ORB and AKAZE.
- These are OpenCV's versions of the methods, not the authors' programs.

## Reading the results

- On real pairs both levers are large and separable on all 1500 pairs: the learned matcher adds 9 to 15 AUC@5 points, learned keypoints add 6 to 14 under the ratio test, and with LightGlue ALIKED beats DISK by 5 and RootSIFT by 8.
- The whole learned stack (ALIKED + LightGlue + MAGSAC++) beats plain SIFT + ratio test by 27 points of AUC@5 on real wide-baseline pairs.
- RootSIFT over SIFT is a small but real gain here (+4 points). The 150-pair run could not see it.
- On rotation the learned upright models fail (DISK 7-30%), SIFT is exact. Scale of 2-4x also favours SIFT. A learned replacement for SIFT that keeps its invariances is still not what these off-the-shelf models are.
- DISK + ratio test has 17% of pairs with no pose. I used the same mutual nearest neighbour plus ratio 0.8 for every extractor, which may not be the matching rule DISK was designed for, so that row is probably a handicapped DISK, not a verdict on DISK descriptors. DISK+LightGlue does not have this problem.

## Limits (read before quoting any number)

- MegaDepth-1500 has two scenes. Differences between methods are separable on these pairs, but they do not prove the same ranking on other scenes (the scene split above already shows a spread).
- Ratio thresholds (0.8 for SIFT-family and DISK, 0.9 for ALIKED) were chosen on the earlier 150-pair run, which overlaps the full test set. The MAGSAC++ and RANSAC thresholds are chosen out of sample.
- 2048 keypoints per image, no pruning in LightGlue, pretrained kornia weights. The sections above use only pretrained weights; the rotation section trains one small model and has its own limits.
- Synthetic pairs: 30 per category, wide intervals, single-photo pairs.
- LightGlue runs with pruning off. Pretrained weights come from kornia and were trained on other data than SIFT-era baselines saw.

## Run it on a Mac (untested)

**`scripts/run_on_mac.sh` has never been run on a Mac.** It was written on Linux and its shell syntax was checked there. Treat it as a starting point, expect to fix small things, and treat every time estimate below as a guess.

CPU only, native macOS (Apple Silicon or Intel). One script creates a virtual environment, installs the pinned packages, downloads
MegaDepth-1500 (retrying when the server answers 429), runs every step resumably and prints the report:

```
SSBENCH_N_PAIRS=100 bash scripts/run_on_mac.sh   # quick check first: times your machine, features are reused later
bash scripts/run_on_mac.sh                       # all 1500 pairs, 1600 px
```

It needs about 9 GB of free disk and Python 3.10 or newer. The ALIKED and DISK extractors peak near 6 GB on the three 1600 x 1600 images,
so a 16 GB Mac is comfortable and an 8 GB Mac will swap. The Apple GPU (MPS) is not used. Expect results within the confidence intervals above,
not identical to the decimal, because math libraries and the OpenCV build differ between machines. The script prints the versions it used (`work/versions.txt`).
The Linux numbers above came from 2 CPU cores in about 6 hours. Nobody has timed a Mac, so any speedup is an estimate until you run the quick check.

## Reproduce

```
pip install opencv-python-headless torch kornia scikit-image pytest
PYTHONPATH=src:tests python -m pytest -q                   # slow tests load pretrained models; add -m 'not slow' to skip them
PYTHONPATH=src python -m ssbench.bench_synth --extractors sift rootsift disk aliked --per-source 6 --out results/synth_main.json
PYTHONPATH=src python -m ssbench.bench_megadepth --root <megadepth1500 dir> --n-pairs 150 --out results/md1500.json   # earlier subset run
# Full run (about 6 hours on 2 CPU cores, 7 GB RAM; resumable, features cached on disk). Per extractor first fill the cache in its own process:
PYTHONPATH=src python -m ssbench.bench_megadepth --root <dir> --n-pairs 0 --max-side 1600 --max-kpts 2048 --cache-dir <cache> --extractors aliked --extract-only
PYTHONPATH=src python -m ssbench.bench_megadepth --root <dir> --n-pairs 0 --max-side 1600 --max-kpts 2048 --cache-dir <cache> --out results/md1500_full_1600.json --resume \
    --configs sift+ratio0.8 rootsift+ratio0.8 rootsift+lightglue aliked+ratio0.9 aliked+lightglue disk+ratio0.8 disk+lightglue \
    --magsac-thresholds 0.25 0.5 1.0 2.0 --ransac-thresholds 0.5 1.0 2.0
PYTHONPATH=src python -m ssbench.analysis results/md1500_full_1600.json
```
The 1600 x 1600 images need about 6 GB of transient memory in the ALIKED and DISK extractors, so run extraction alone, with nothing else heavy open.

Rotation experiments (train, then evaluate; the training images are a directory of JPEGs, 2,500 for training plus the 100 last by name for validation):
```
PYTHONPATH=src python -m ssbench.finetune --images <coco_dir> --out ckpt --tag rot3 --steps 1200 --batch 4 --lr 5e-5 --w-score 5 --threads 2 --val-every 100 --ckpt-every 50   # add --resume to continue
SSBENCH_CKPT_DIR=ckpt PYTHONPATH=src python -m ssbench.bench_rotated megadepth --root <dir> --extractors sift aliked aliked_rot alikedft_rot3 --n-pairs 60 --seed 0 --max-side 640 --max-kpts 1024 --out results/rot_md_dev.json   # development pairs
SSBENCH_CKPT_DIR=ckpt PYTHONPATH=src python -m ssbench.bench_rotated synth --extractors sift aliked aliked_rot alikedft_rot3 --per-source 4 --out results/rot_synth_tta.json
# v2: wider scale range in training, then fresh-pair evaluation (seed 1)
PYTHONPATH=src python -m ssbench.finetune --images <coco_dir> --out ckpt --tag rot4 --steps 1200 --batch 4 --lr 5e-5 --threads 2 --val-every 150 --ckpt-every 50 --w-score 5 --scale-min 0.8 --scale-max 1.25 --wide-scale-min 0.5 --wide-scale-max 2.0 --wide-prob 0.6 --seed 1
SSBENCH_CKPT_DIR=ckpt PYTHONPATH=src python -m ssbench.bench_rotated synth --extractors aliked_rot alikedft_rot4 --per-source 8 --seed 1 --modes sim --out results/rot2_synth_fresh_sim.json
SSBENCH_CKPT_DIR=ckpt PYTHONPATH=src python -m ssbench.bench_rotated megadepth --root <dir> --extractors sift aliked aliked_rot alikedft_rot3 alikedft_rot4 --n-pairs 60 --seed 1 --max-side 640 --max-kpts 1024 --exclude-from results/rot_md_dev.json --out results/rot_md_fresh.json   # add --resume to continue an interrupted run
# tables: one threshold for every row (0.25 px was chosen on the development pairs), sweep over all thresholds, paired differences
PYTHONPATH=src python -m ssbench.bench_rotated megadepth --report results/rot_md_fresh.json --threshold 0.25 --sweep --compare alikedft_rot4+lightglue+tta4 sift+ratio0.8+plain
# figures used in this README
PYTHONPATH=src python -m ssbench.figures --md results/rot_md_fresh.json --synth results/rot2_synth_fresh_sim.json results/rot2_synth_fresh_sift.json --out results/figures
# round three: steerers, diagnostics, detector/descriptor swap, steer mode, timing
PYTHONPATH=src python -m ssbench.steerer fit --images <coco_dir> --extractor aliked_rot --out checkpoints/steerers
PYTHONPATH=src python -m ssbench.diagnose --coco <coco_dir> --megadepth <dir> --names-from results/rot_md_dev.json --steer aliked aliked_rot alikedft_rot3 alikedft_rot4 --out results/diagnose.json
SSBENCH_CKPT_DIR=ckpt PYTHONPATH=src python -m ssbench.bench_rotated megadepth --root <dir> --extractors aliked aliked_rot alikedft_rot4 --modes steer --n-pairs 60 --seed 1 --max-side 640 --max-kpts 1024 --exclude-from results/rot_md_dev.json --out results/rot_md_fresh_steer.json
SSBENCH_CKPT_DIR=ckpt PYTHONPATH=src python -m ssbench.bench_rotated megadepth --root <dir> --extractors alikedhyb_aliked_rot__alikedft_rot4 alikedhyb_alikedft_rot4__aliked_rot --modes tta4 --n-pairs 60 --seed 1 --max-side 640 --max-kpts 1024 --exclude-from results/rot_md_dev.json --out results/rot_md_fresh_hybrid.json
PYTHONPATH=src python -m ssbench.bench_rotated megadepth --report results/rot_md_fresh.json results/rot_md_fresh_steer.json results/rot_md_fresh_hybrid.json --threshold 0.25 --compare aliked_rot+lightglue+steer aliked_rot+lightglue+tta4
PYTHONPATH=src python -m ssbench.steerer time --extractor aliked_rot --images <a few MegaDepth images>
# round four: descriptor-only fine-tune, steer2, multi-scale
PYTHONPATH=src python -m ssbench.finetune --images <coco_dir> --out ckpt --tag rot5 --steps 1000 --batch 4 --lr 5e-5 --threads 2 --val-every 250 --ckpt-every 50 --scale-min 0.8 --scale-max 1.25 --wide-scale-min 0.5 --wide-scale-max 2.0 --wide-prob 0.6 --seed 2 --init aliked-n16rot --teacher aliked-n16 --points-from aliked-n16rot --desc-only
SSBENCH_CKPT_DIR=checkpoints PYTHONPATH=src python -m ssbench.bench_rotated megadepth --root <dir> --extractors alikedhyb_aliked_rot__alikedft_aliked_rot5 --modes tta4 steer2 --n-pairs 60 --seed 1 --max-side 640 --max-kpts 1024 --exclude-from results/rot_md_dev.json --out results/rot_md_fresh_v3.json
SSBENCH_CKPT_DIR=checkpoints PYTHONPATH=src python -m ssbench.bench_rotated synth --extractors sift aliked aliked_rot alikedms_aliked alikedms_aliked_rot --categories scale --per-source 8 --seed 1 --modes plain tta4 --out results/rot_synth_scale_multiscale.json
# round five: Ziggurat detector ablation and fresh-pair test
PYTHONPATH=src python -m ssbench.diagnose --coco <coco_dir> --megadepth <dir> --names-from results/rot_md_dev.json --n-images 20 --no-desc --extractors alikedhyb_aliked_rot__alikedft_rot5 alikedzig_base__alikedft_rot5 alikedzig_c4__alikedft_rot5 alikedzig_full__alikedft_rot5 --out results/diagnose_ziggurat.json
python scripts/summarize_detector_ablation.py results/diagnose_ziggurat.json
SSBENCH_CKPT_DIR=ckpt PYTHONPATH=src python -m ssbench.bench_rotated megadepth --root <dir> --extractors alikedzig_full__alikedft_rot5 --modes tta4 --n-pairs 60 --seed 1 --max-side 640 --max-kpts 1024 --exclude-from results/rot_md_dev.json --out results/rot_md_fresh_zig_full.json
# round six: post-match refinement, development then fresh pairs
SSBENCH_CKPT_DIR=ckpt PYTHONPATH=src python -m ssbench.bench_rotated megadepth --root <dir> --extractors aliked_rot alikedhyb_aliked_rot__alikedft_aliked_rot5 --modes tta4 --refine refL refG --n-pairs 60 --seed 1 --max-side 640 --max-kpts 1024 --exclude-from results/rot_md_dev.json --out results/rot_md_fresh_refine_learned.json
# round seven: DASH (build once with scripts/build_native.sh)
FULL="--root <dir> --n-pairs 0 --max-side 1600 --max-kpts 2048 --cache-dir work/feat_cache --resume --magsac-thresholds 0.25 0.5 1.0 2.0 --ransac-thresholds 0.5 1.0 2.0"
PYTHONPATH=src python -m ssbench.bench_megadepth $FULL --out results/md1500_full_1600_dash.json --configs rootsift+ratio0.8 rootsift+ratio0.9 dash+ratio0.8 dash+ratio0.9 dash_rootsift+ratio0.8 dash_rootsift+lightglue
PYTHONPATH=src python scripts/report_dash.py --root <dir>
PYTHONPATH=src python -m ssbench.bench_rotated megadepth --root <dir> --extractors sift dash --n-pairs 60 --seed 1 --max-side 640 --max-kpts 1024 --exclude-from results/rot_md_dev.json --out results/rot_md_fresh_dash.json
PYTHONPATH=src python -m ssbench.bench_rotated synth --extractors sift dash --categories scale --per-source 8 --seed 1 --out results/rot_synth_scale_dash.json
PYTHONPATH=src python -m ssbench.bench_synth --per-source 6 --extractors sift dash --out results/synth_dash.json
PYTHONPATH=src python scripts/time_dash.py --root <dir>
# round eight: upright, larger budget, 3D-trained projection and scorer. Same flags as round seven, with --ransac-for none
PYTHONPATH=src python -m ssbench.dash_train extract --scenes <posed scenes> --out <data> && PYTHONPATH=src python -m ssbench.dash_train fit --data <data> --out src/dashcv/model_3d.npz
# --max-kpts 2048 --configs dash_upright+ratio0.8 dash3d+ratio0.8 aliked+ratio0.8 ... --out results/md1500_upright_2048.json (and ratio0.9); --max-kpts 8192 --out results/md1500_budget_8192.json
# ScanNet-1500: --root <scannet1500> --max-side 640 --max-kpts 2048 --out results/scannet1500_640_dash.json
PYTHONPATH=src python scripts/report_dash3d.py --root <dir> && PYTHONPATH=src python scripts/time_dash3d.py --root <dir>
# round nine: one rotation per pair, and C++ against Python timing
PYTHONPATH=src python -m ssbench.bench_pair_rotation --root <dir> --out results/pair_rotation.json
PYTHONPATH=src python scripts/time_native.py --root <dir>
# round ten: AdaLAM filter, on features cached by bench_megadepth
PYTHONPATH=src python -m ssbench.bench_adalam --root <dir> --cache work/feat_cache --scene 0022 --out results/adalam_md0022.json --variants "ratio 0.8" "ratio 0.9" "adalam" "adalam mutual" --configs dash_upright_1600_8192 aliked_1600_2048 dash3d_1600_2048 dash3d_1600_8192 aliked_low_1600_8192 rootsift_1600_2048
PYTHONPATH=src python scripts/report_adalam.py results/adalam_md1500.json results/adalam_md0022.json results/adalam_scannet.json > results/adalam_report.md
# round eleven: LightGlue on DASH
PYTHONPATH=src python -m ssbench.lg_train warm --scenes <posed scenes> --out src/ssbench/lightglue_warm.npz
PYTHONPATH=src python -m ssbench.lg_train extract --scenes <posed scenes> --out <data> --pairs 150
PYTHONPATH=src python -m ssbench.lg_train train --data <data> --warm src/ssbench/lightglue_warm.npz --out work/lg_pilot.pt --steps 450 --batch 4 --kpts 1024 --lr 5e-5 --warmup 50 --workers 0 --val-every 150 --val-pairs 60 --last-layer-only   # started with --steps 900, cut to 450 at step 150
PYTHONPATH=src python -m ssbench.bench_lightglue_dash --root <dir> --cache work/feat_cache --warm src/ssbench/lightglue_warm.npz --weights work/lg_pilot.npz --step 5 --stock --out results/lightglue_dash_pilot.json
# round twelve: full training (needs a Modal account), then the full tests; ScanNet: --root <scannet1500> --cache <its cache> --res 640
modal run --detach scripts/modal_lightglue.py && modal volume get ssbench-lightglue ckpt.npz work/lg_gpu_best.npz
PYTHONPATH=src python -m ssbench.bench_lightglue_dash --root <dir> --cache work/feat_cache --weights work/lg_gpu_best.npz --name "dash3d+lightglue gpu best" --stock --skip rootsift --out results/lightglue_dash_md1500.json
PYTHONPATH=src python scripts/report_lightglue_dash.py results/lightglue_dash_md1500.json
# round thirteen: clone github.com/verlab/accelerated_features, pip install poselib tqdm
SSBENCH_XFEAT_DIR=<clone> PYTHONPATH=src python -m ssbench.bench_xfeat extract --root <dir> --cache <cache> --configs xfeat_1600_4096
SSBENCH_XFEAT_DIR=<clone> PYTHONPATH=src python -m ssbench.bench_xfeat run --root <dir> --cache <cache> --out r.json --estimator poselib --thresholds .5 1 2.5 --methods "xfeat_1600_4096|lighterglue"      # poselib10k on ScanNet
PYTHONPATH=src python scripts/report_xfeat.py results/xfeat_md1500.json results/xfeat_scannet.json > results/xfeat_report.md
# round fourteen: viewpoint correction. ScanNet: --root <scannet1500> --side 1296 --kpts 4096 --estimators "poselib10k 4.5" --out results/views_scannet.json
PYTHONPATH=src python -m ssbench.bench_views --root <dir> --side 1600 --kpts 8192 --estimators "poselib 2.5" "magsac 0.25" --out results/views_md1500.json
PYTHONPATH=src python -m ssbench.bench_views --report results/views_md1500.json results/views_scannet.json > results/views_report.md
# round fifteen: archives from https://www.cs.ubc.ca/research/image-matching-challenge/2021/data/
PYTHONPATH=src python -m ssbench.imc --src <validation-phototourism> --out <val> --scenes sacre_coeur reichstag
PYTHONPATH=src python -m ssbench.imc --src <test-gt-phototourism> --out <test>
bash scripts/run_imc.sh <val> <cache> val.json all && PYTHONPATH=src python scripts/report_imc.py choose val.json choices.json
bash scripts/run_imc.sh <test> <cache> test.json choices.json && PYTHONPATH=src python scripts/report_imc.py test <test> test.json choices.json
# round sixteen: <scene>_dslr_undistorted.7z from https://www.eth3d.net/data/, one folder per scene, photos reduced to 1600 px. The scene lists are in docs/eth3d_protocol.md
PYTHONPATH=src python -m ssbench.eth3d --src <scenes> --out <tune> --scenes door lounge pipes ... && PYTHONPATH=src python -m ssbench.eth3d --src <scenes> --out <test> --scenes ...
PYTHONPATH=src python scripts/run_eth3d.py tune <tune> <cache> tune.json choices.json      # and ssbench.bench_views --root <tune> at 1024 and 1600 px, then report_eth3d.py views_choices
PYTHONPATH=src python scripts/run_eth3d.py test <test> <cache> test.json choices.json && PYTHONPATH=src python scripts/run_eth3d_views.py <test> views_choices.json test_views
PYTHONPATH=src python scripts/report_eth3d.py report <test> test.json choices.json views_choices.json test_views_*.json > results/eth3d_report.md
# round seventeen: match growing and saddle points, on the folders of the rounds above. The stored results of bench_views.py supply the baselines
PYTHONPATH=src python -m ssbench.bench_grow --root <test> --side 1600 --kpts 8192 --estimators "poselib10k 2.5" --out results/grow_imc_pt.json       # PragueParks: --side 1024 --estimators "poselib10k 4"
PYTHONPATH=src python -m ssbench.bench_grow --root <megadepth1500> --side 1600 --kpts 8192 --estimators "poselib 2.5" "magsac 0.25" --out results/grow_md1500.json      # ScanNet: --side 1296 --kpts 4096 --estimators "poselib10k 4.5"
bash scripts/report_grow.sh > results/grow_report.md && PYTHONPATH=src python scripts/time_grow.py --root <megadepth1500> --pairs 12 --out results/grow_timing.json
# round eighteen: needs a Modal account. <test> with real files instead of links
SSBENCH_XFEAT_DIR=<clone> ETH3D_TEST=<test> modal run scripts/modal_head_to_head.py
PYTHONPATH=src python scripts/report_head_to_head.py <test> results/gpu_head_to_head_{t4,a10,a100}.json > results/gpu_head_to_head_report.md
# round nineteen: fast=True. PragueParks, MegaDepth and ScanNet: sizes and estimators as in round seventeen
PYTHONPATH=src python -m ssbench.bench_fast --root <test> --side 1600 --kpts 8192 --estimators "poselib10k 2.5" --out results/fast_imc_pt.json --against results/imc_pt_views.json      # then --report instead of --root
PYTHONPATH=src python scripts/time_fast.py --root <megadepth1500> --out results/fast_timing.json
# front-page figures of the README
PYTHONPATH=src python -m ssbench.figures final --md results/rot_md_fresh.json results/rot_md_fresh_steer2.json results/rot_md_fresh_v3.json results/rot_md_fresh_zig_full.json results/rot_md_fresh_refine_learned.json --synth results/rot_synth_scale_multiscale.json results/rot_synth_scale_v3.json
```
