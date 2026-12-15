MegaDepth-1500 subset: 150 pairs, long side 1024, 2048 keypoints, magsac. AUC in %, 95% bootstrap interval for AUC@5.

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

MegaDepth-1500 subset: 150 pairs, long side 1024, 2048 keypoints, ransac. AUC in %, 95% bootstrap interval for AUC@5.

| config | threshold | AUC@5 [95% CI] | AUC@10 | AUC@20 | matches |
|---|---|---|---|---|---|
| rootsift+lightglue | 0.5 px | 54.0 [48.2-59.0] | 70.3 | 81.5 | 355 |
| aliked+lightglue | 0.5 px | 45.8 [40.3-51.0] | 65.8 | 79.5 | 667 |
| aliked+ratio0.9 | 0.5 px | 43.3 [38.4-48.5] | 62.2 | 75.4 | 511 |
| disk+lightglue | 0.5 px | 37.1 [31.7-42.5] | 57.0 | 74.0 | 892 |
| aliked+ratio0.8 | 0.5 px | 39.1 [33.2-45.1] | 55.2 | 68.9 | 381 |
| rootsift+ratio0.8 | 0.5 px | 38.2 [32.5-43.8] | 54.5 | 69.7 | 182 |
| sift+ratio0.8 | 0.5 px | 37.8 [32.0-43.5] | 51.8 | 64.4 | 184 |
| rootsift+ratio0.9 | 0.5 px | 34.3 [28.6-39.6] | 49.1 | 62.8 | 320 |
| disk+ratio0.9 | 0.5 px | 30.8 [25.6-36.0] | 50.0 | 65.1 | 605 |
| sift+ratio0.9 | 1.0 px | 28.5 [22.9-33.8] | 43.0 | 56.7 | 321 |
| disk+ratio0.8 | 0.5 px | 26.1 [21.0-31.0] | 42.9 | 57.7 | 429 |
