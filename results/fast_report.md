## test_pt: 1800 pairs, long side 1600, 8192 keypoints

| method | pose estimator, px | AUC@5 without | with fast=True | difference [95%, pairs] | [95%, whole scenes] | matches | median time per pair, 1 thread |
|---|---|---|---|---|---|---|---|
| DASH + AdaLAM | poselib10k 2.5 | 62.6 | 62.2 | -0.37 [-0.90, +0.16] | -0.37 [-0.66, -0.02] | 1135 to 1130 | 310 ms |
| twice the keypoints | poselib10k 2.5 | 64.9 | 65.4 | +0.51 [+0.04, +0.96] | +0.51 [+0.09, +0.94] | 1969 to 1952 | 460 ms |

## test_pp: 600 pairs, long side 1024, 8192 keypoints

| method | pose estimator, px | AUC@5 without | with fast=True | difference [95%, pairs] | [95%, whole scenes] | matches | median time per pair, 1 thread |
|---|---|---|---|---|---|---|---|
| DASH + AdaLAM | poselib10k 4 | 63.5 | 64.3 | +0.78 [+0.29, +1.32] | +0.78 [+0.62, +0.87] | 1078 to 1071 | 175 ms |
| twice the keypoints | poselib10k 4 | 65.9 | 66.0 | +0.15 [-0.59, +0.94] | +0.15 [-0.69, +1.12] | 1456 to 1442 | 228 ms |

## megadepth1500: 1500 pairs, long side 1600, 8192 keypoints

| method | pose estimator, px | AUC@5 without | with fast=True | difference [95%, pairs] | [95%, whole scenes] | matches | median time per pair, 1 thread |
|---|---|---|---|---|---|---|---|
| DASH + AdaLAM | poselib 2.5 | 65.5 | 65.6 | +0.14 [-0.23, +0.55] | too few scenes | 1270 to 1268 | 304 ms |
| twice the keypoints | poselib 2.5 | 65.5 | 65.6 | +0.12 [-0.27, +0.56] | too few scenes | 1948 to 1943 | 434 ms |
| DASH + AdaLAM | magsac 0.25 | 61.0 | 60.7 | -0.30 [-1.01, +0.41] | too few scenes | 1270 to 1268 | 304 ms |
| twice the keypoints | magsac 0.25 | 61.0 | 60.3 | -0.75 [-1.46, -0.07] | too few scenes | 1948 to 1943 | 434 ms |

## scannet1500: 1500 pairs, long side 1296, 4096 keypoints

| method | pose estimator, px | AUC@5 without | with fast=True | difference [95%, pairs] | [95%, whole scenes] | matches | median time per pair, 1 thread |
|---|---|---|---|---|---|---|---|
| DASH + AdaLAM | poselib10k 4.5 | 16.2 | 16.2 | +0.01 [-0.45, +0.51] | +0.01 [-0.54, +0.51] | 228 to 230 | 152 ms |
| twice the keypoints | poselib10k 4.5 | 16.5 | 16.2 | -0.32 [-0.82, +0.25] | -0.32 [-0.83, +0.16] | 306 to 309 | 209 ms |

