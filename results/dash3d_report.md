# DASH trained on posed 3D pairs, against ALIKED

Pose AUC in %, MAGSAC++, pixel threshold tuned on the other half of the pairs, ratio-test matching.

## MegaDepth-1500, 1600 px, 2048 keypoints

| config | AUC@5 | AUC@10 | AUC@20 | 0015 AUC@5 | 0022 AUC@5 | matches |
|---|---|---|---|---|---|---|
| dash3d+ratio0.8 | 55.9 | 70.9 | 81.6 | 61.4 | 52.4 | 280 |
| aliked+ratio0.9 | 54.9 | 68.8 | 79.2 | 66.6 | 47.1 | 561 |
| aliked+ratio0.8 | 54.7 | 67.6 | 77.1 | 65.8 | 47.3 | 416 |
| dash3d+ratio0.9 | 53.8 | 69.2 | 80.9 | 60.7 | 49.1 | 382 |
| dash_upright+ratio0.8 | 51.5 | 67.3 | 79.0 | 56.1 | 48.6 | 268 |
| dash_upright+ratio0.9 | 50.2 | 66.4 | 79.2 | 53.5 | 48.0 | 373 |
| dash+ratio0.8 | 47.7 | 63.3 | 75.7 | 50.0 | 46.2 | 229 |
| dash+ratio0.9 | 46.4 | 62.6 | 75.2 | 47.8 | 45.5 | 333 |
| dash_rootsift+ratio0.8 | 43.1 | 58.8 | 71.3 | 44.9 | 42.0 | 219 |
| rootsift+ratio0.8 | 40.8 | 55.4 | 68.0 | 41.9 | 40.2 | 178 |
| rootsift+ratio0.9 | 29.7 | 44.5 | 57.8 | 29.0 | 30.2 | 321 |

| paired AUC@5 difference | points [95% CI] |
|---|---|
| dash3d+ratio0.8 vs aliked+ratio0.9 | +1.1 [-0.6, +2.7] |
| dash_upright+ratio0.8 vs aliked+ratio0.9 | -3.3 [-5.1, -1.6] |
| dash3d+ratio0.8 vs dash_upright+ratio0.8 | +4.4 [+2.7, +5.9] |
| dash_upright+ratio0.8 vs dash+ratio0.8 | +3.9 [+2.4, +5.5] |
| dash3d+ratio0.8 vs rootsift+ratio0.8 | +15.1 [+13.2, +17.1] |

## MegaDepth-1500, 1600 px, 8192 keypoints

| config | AUC@5 | AUC@10 | AUC@20 | 0015 AUC@5 | 0022 AUC@5 | matches |
|---|---|---|---|---|---|---|
| dash_upright+ratio0.8 | 58.9 | 73.6 | 83.6 | 66.9 | 53.6 | 908 |
| dash3d+ratio0.8 | 58.8 | 73.9 | 84.2 | 67.6 | 53.0 | 947 |
| aliked+ratio0.9 | 54.2 | 68.6 | 79.1 | 66.3 | 46.2 | 856 |
| aliked+ratio0.8 | 53.8 | 67.4 | 77.2 | 63.2 | 47.7 | 608 |
| aliked_low+ratio0.8 | 51.8 | 65.8 | 76.0 | 61.1 | 45.7 | 1046 |

| paired AUC@5 difference | points [95% CI] |
|---|---|
| dash3d+ratio0.8 vs aliked+ratio0.9 | +4.6 [+3.1, +6.1] |
| dash3d+ratio0.8 vs aliked_low+ratio0.8 | +7.0 [+5.5, +8.6] |
| dash_upright+ratio0.8 vs aliked+ratio0.9 | +4.6 [+3.2, +6.2] |
| dash_upright+ratio0.8 vs aliked_low+ratio0.8 | +7.0 [+5.5, +8.6] |
| dash3d+ratio0.8 vs dash_upright+ratio0.8 | -0.1 [-1.5, +1.4] |

## ScanNet-1500, 640 px, 2048 keypoints (never used for any choice)

| config | AUC@5 | AUC@10 | AUC@20 | matches |
|---|---|---|---|---|
| dash_upright+ratio0.9 | 14.2 | 28.5 | 43.2 | 209 |
| dash3d+ratio0.8 | 13.6 | 27.1 | 41.5 | 122 |
| dash_upright+ratio0.8 | 13.6 | 27.4 | 41.7 | 124 |
| dash3d+ratio0.9 | 13.0 | 27.5 | 42.4 | 226 |
| aliked+ratio0.9 | 11.9 | 24.0 | 37.5 | 67 |
| aliked_low+ratio0.9 | 11.3 | 23.5 | 37.5 | 154 |
| rootsift+ratio0.8 | 10.8 | 22.5 | 35.8 | 68 |
| aliked+ratio0.8 | 9.3 | 19.4 | 30.6 | 40 |
| aliked_low+ratio0.8 | 8.5 | 18.4 | 30.0 | 73 |

| paired AUC@5 difference | points [95% CI] |
|---|---|
| dash3d+ratio0.8 vs aliked+ratio0.9 | +1.8 [+0.6, +3.0] |
| dash3d+ratio0.8 vs aliked_low+ratio0.9 | +2.3 [+1.2, +3.5] |
| dash_upright+ratio0.9 vs aliked+ratio0.9 | +2.4 [+1.3, +3.6] |
| dash_upright+ratio0.9 vs aliked_low+ratio0.9 | +2.9 [+1.7, +4.1] |
| dash3d+ratio0.8 vs dash_upright+ratio0.9 | -0.6 [-1.6, +0.5] |
| dash3d+ratio0.8 vs rootsift+ratio0.8 | +2.8 [+1.7, +4.0] |

## Each method at its best MegaDepth setting, whatever the budget

| paired AUC@5 difference | points [95% CI] |
|---|---|
| dash3d+ratio0.8 @8192 (58.8) vs aliked+ratio0.9 @2048 (54.9) | +3.9 [+2.5, +5.4] |
| dash_upright+ratio0.8 @8192 (58.9) vs aliked+ratio0.9 @2048 (54.9) | +4.0 [+2.4, +5.6] |
