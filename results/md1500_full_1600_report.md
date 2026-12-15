1500 pairs, long side 1600, 2048 keypoints, magsac; threshold tuned on the other half of the pairs.

| config | AUC@5 [95% CI] | AUC@10 | AUC@20 | thresholds chosen (px) | no-pose pairs | matches/pair | oracle AUC@5 |
|---|---|---|---|---|---|---|---|
| aliked+lightglue | 63.5 [61.6-65.2] | 76.4 | 85.5 | 0.5/0.25 | 1.5% | 715 | 63.8 |
| disk+lightglue | 58.3 [56.5-60.1] | 72.0 | 82.1 | 0.5/0.5 | 1.1% | 762 | 58.3 |
| rootsift+lightglue | 55.9 [54.1-57.6] | 70.3 | 81.0 | 0.25/0.25 | 1.5% | 335 | 55.9 |
| aliked+ratio0.9 | 54.6 [52.8-56.3] | 68.7 | 79.2 | 0.25/0.25 | 0.7% | 544 | 54.6 |
| disk+ratio0.8 | 47.4 [45.4-49.3] | 59.2 | 67.9 | 0.25/0.25 | 17.2% | 347 | 47.4 |
| rootsift+ratio0.8 | 40.8 [39.0-42.6] | 55.4 | 68.0 | 0.25/0.25 | 0.8% | 178 | 40.8 |
| sift+ratio0.8 | 36.5 [34.6-38.4] | 50.7 | 62.8 | 0.25/0.25 | 1.0% | 183 | 36.5 |

1500 pairs, long side 1600, 2048 keypoints, ransac; threshold tuned on the other half of the pairs.

| config | AUC@5 [95% CI] | AUC@10 | AUC@20 | thresholds chosen (px) | no-pose pairs | matches/pair | oracle AUC@5 |
|---|---|---|---|---|---|---|---|
| aliked+lightglue | 52.1 [50.2-53.8] | 68.3 | 80.4 | 0.5/0.5 | 1.3% | 715 | 52.1 |
| rootsift+lightglue | 47.3 [45.6-49.0] | 63.7 | 76.5 | 0.5/0.5 | 1.1% | 335 | 47.3 |
| aliked+ratio0.9 | 47.4 [45.5-49.2] | 63.4 | 75.9 | 0.5/0.5 | 1.1% | 544 | 47.4 |
| disk+lightglue | 45.3 [43.5-47.2] | 62.5 | 75.8 | 0.5/0.5 | 0.9% | 762 | 45.3 |
| rootsift+ratio0.8 | 35.4 [33.3-37.3] | 49.9 | 62.9 | 0.5/0.5 | 0.9% | 178 | 35.4 |
| disk+ratio0.8 | 34.2 [32.3-36.1] | 49.2 | 61.8 | 0.5/0.5 | 16.9% | 347 | 34.2 |
| sift+ratio0.8 | 32.0 [30.2-33.8] | 46.2 | 59.6 | 1.0/1.0 | 0.7% | 183 | 32.0 |

