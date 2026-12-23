# DASH on MegaDepth-1500

Long side 1600, 2048 keypoints, MAGSAC++, threshold tuned on the other half of the pairs. AUC in %.
DASH was developed on scene 0015, so scene 0022 (900 pairs) is its held-out result.

| config | 0022 AUC@5 [95% CI] | 0022 AUC@10 | 0015 AUC@5 (seen by DASH) | all AUC@5 | matches/pair |
|---|---|---|---|---|---|
| dash_rootsift+lightglue | 56.2 [54.0-58.3] | 70.9 | 60.0 | 57.7 | 411 |
| aliked+lightglue | 56.0 [53.7-58.2] | 70.8 | 74.7 | 63.5 | 715 |
| rootsift+lightglue | 54.3 [51.8-56.6] | 69.1 | 58.3 | 55.9 | 335 |
| disk+lightglue | 49.9 [47.6-52.2] | 65.0 | 70.9 | 58.3 | 762 |
| aliked+ratio0.9 | 46.6 [44.4-48.8] | 62.4 | 66.7 | 54.6 | 544 |
| dash+ratio0.8 | 46.2 [44.0-48.5] | 63.0 | 50.0 | 47.7 | 229 |
| dash+ratio0.9 | 45.5 [43.2-47.9] | 62.5 | 47.8 | 46.4 | 333 |
| dash_rootsift+ratio0.8 | 42.0 [39.6-44.4] | 58.8 | 44.9 | 43.1 | 219 |
| rootsift+ratio0.8 | 40.2 [37.9-42.7] | 56.0 | 41.9 | 40.8 | 178 |
| disk+ratio0.8 | 39.7 [37.2-42.3] | 52.1 | 59.0 | 47.4 | 347 |
| sift+ratio0.8 | 35.4 [32.9-37.6] | 51.4 | 38.3 | 36.5 | 183 |
| rootsift+ratio0.9 | 30.2 [27.9-32.7] | 46.6 | 29.0 | 29.7 | 321 |

Paired bootstrap of AUC@5 differences in points, 2000 resamples.

| comparison | scene 0022 [95% CI] | all pairs [95% CI] |
|---|---|---|
| dash+ratio0.9 vs rootsift+ratio0.8 | +5.3 [+3.1, +7.5] | +5.6 [+3.9, +7.3] |
| dash+ratio0.9 vs rootsift+ratio0.9 | +15.3 [+13.0, +17.7] | +16.7 [+14.9, +18.5] |
| dash+ratio0.9 vs aliked+ratio0.9 | -1.1 [-3.4, +1.4] | -8.2 [-10.1, -6.3] |
| dash+ratio0.9 vs disk+ratio0.8 | +5.8 [+3.3, +8.4] | -1.0 [-2.9, +1.0] |
| dash+ratio0.9 vs rootsift+lightglue | -8.8 [-10.9, -6.6] | -9.5 [-11.2, -7.8] |
| dash+ratio0.9 vs aliked+lightglue | -10.5 [-12.8, -8.1] | -17.1 [-18.9, -15.2] |
| dash_rootsift+ratio0.8 vs rootsift+ratio0.8 | +1.8 [-0.3, +4.0] | +2.3 [+0.6, +3.9] |
| dash_rootsift+lightglue vs rootsift+lightglue | +2.0 [+0.2, +3.7] | +1.9 [+0.4, +3.3] |
| dash_rootsift+lightglue vs aliked+lightglue | +0.2 [-1.9, +2.2] | -5.7 [-7.4, -4.2] |

Reproduction check, rootsift+ratio0.8: stored AUC@5 40.8, re-run here 40.8; matches 177.7 and 177.7.
