1500 MegaDepth-1500 pairs, long side 1600, ratio 0.8, MAGSAC++ at 0.25 px, mean over 3 match orders. AUC in %.

| DASH variant, second photo, keypoints | AUC@5 | AUC@10 | AUC@20 | matches | voted angle within 15 degrees of the turn |
|---|---|---|---|---|---|
| per-keypoint, turned, 8192 | 56.7 | 72.0 | 82.8 | 734 |  |
| per-pair, turned, 8192 | 58.4 | 73.2 | 83.6 | 856 | 99.3% |
| per-pair, AdaLAM, turned, 8192 | 60.5 | 74.8 | 84.8 | 1274 | 99.3% |
| true angle, turned, 8192 | 57.8 | 72.8 | 83.4 | 841 |  |
| per-pair, upright, 8192 | 57.7 | 72.6 | 83.4 | 875 | 99.4% |
| assumed upright, upright, 8192 | 57.5 | 72.7 | 83.5 | 860 |  |
| per-keypoint, turned, 2048 | 46.9 | 62.1 | 74.5 | 204 |  |
| per-pair 3D-trained, turned, 2048 | 55.3 | 70.6 | 81.7 | 274 | 99.2% |
| per-pair 3D-trained, AdaLAM, turned, 2048 | 57.5 | 72.4 | 82.8 | 361 | 99.2% |
| assumed upright 3D-trained, upright, 2048 | 55.3 | 70.6 | 81.5 | 273 |  |

| difference in AUC@5 | points [95% CI] |
|---|---|
| per-pair, AdaLAM, turned, 8192, minus per-pair, turned, 8192 | +2.1 [+1.1, +3.0] |
| per-pair 3D-trained, AdaLAM, turned, 2048, minus per-pair 3D-trained, turned, 2048 | +2.1 [+1.2, +3.1] |
| per-pair, turned, 8192, minus per-keypoint, turned, 8192 | +1.7 [+0.8, +2.5] |
| per-pair, turned, 8192, minus true angle, turned, 8192 | +0.6 [-0.2, +1.5] |
| per-pair, upright, 8192, minus assumed upright, upright, 8192 | +0.2 [-0.6, +1.0] |
| per-pair, turned, 8192, minus assumed upright, upright, 8192 | +0.9 [-0.1, +1.7] |
| per-pair 3D-trained, turned, 2048, minus per-keypoint, turned, 2048 | +8.4 [+7.1, +9.7] |
| per-pair 3D-trained, turned, 2048, minus assumed upright 3D-trained, upright, 2048 | +0.0 [-0.9, +0.9] |
