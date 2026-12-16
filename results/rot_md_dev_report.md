MegaDepth-1500 subset, 60 pairs, long side 640, 1024 keypoints, MAGSAC++ inlier threshold 0.25 px for every row. Second image rotated by a random angle in [-180, 180] (plain, tta4) or not at all (upright). AUC in %.

| config | AUC@5 [95% CI] | AUC@10 | AUC@20 | matches | rotation picked right |
|---|---|---|---|---|---|
| aliked+lightglue+upright | 58.1 [49.8-66.0] | 74.7 | 86.7 | 350 |  |
| aliked+lightglue+plain | 10.9 [4.9-17.8] | 13.7 | 15.9 | 79 |  |
| aliked+lightglue+tta4 | 46.9 [38.4-55.7] | 62.2 | 77.0 | 314 | 97% |
| aliked+ratio0.9+upright | 50.3 [40.9-58.4] | 65.2 | 77.3 | 291 |  |
| aliked+ratio0.9+plain | 5.7 [1.7-10.8] | 8.5 | 10.1 | 30 |  |
| aliked+ratio0.9+tta4 | 35.0 [26.3-43.6] | 48.7 | 61.2 | 174 | 100% |
| aliked_rot+lightglue+upright | 54.8 [45.0-63.9] | 68.3 | 80.0 | 395 |  |
| aliked_rot+lightglue+plain | 16.8 [9.9-24.8] | 22.0 | 26.8 | 140 |  |
| aliked_rot+lightglue+tta4 | 52.5 [42.8-61.4] | 67.4 | 79.1 | 363 | 87% |
| aliked_rot+ratio0.9+upright | 44.4 [34.0-53.9] | 60.7 | 73.8 | 301 |  |
| aliked_rot+ratio0.9+plain | 12.6 [6.2-20.0] | 16.2 | 21.9 | 59 |  |
| aliked_rot+ratio0.9+tta4 | 46.3 [36.7-55.7] | 61.7 | 74.4 | 248 | 95% |
| alikedft_rot3+lightglue+upright | 58.6 [49.0-66.9] | 73.1 | 84.3 | 329 |  |
| alikedft_rot3+lightglue+plain | 10.0 [4.1-16.7] | 14.6 | 20.5 | 115 |  |
| alikedft_rot3+lightglue+tta4 | 39.5 [29.9-49.9] | 55.7 | 71.1 | 301 | 82% |
| alikedft_rot3+ratio0.9+upright | 43.5 [34.4-52.9] | 61.1 | 75.4 | 255 |  |
| alikedft_rot3+ratio0.9+plain | 8.0 [3.4-12.9] | 11.3 | 15.4 | 46 |  |
| alikedft_rot3+ratio0.9+tta4 | 32.3 [23.6-41.1] | 49.8 | 65.8 | 202 | 98% |
| sift+ratio0.8+plain | 29.0 [20.1-38.8] | 43.0 | 56.9 | 94 |  |

AUC@5 (%) by MAGSAC++ inlier threshold in px

| config | 0.125 | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|
| aliked+lightglue+plain | 9.9 | 10.9 | 8.7 | 7.7 | 7.4 |
| aliked+lightglue+tta4 | 43.5 | 46.9 | 45.6 | 39.1 | 40.1 |
| aliked+lightglue+upright | 56.2 | 58.1 | 54.7 | 52.8 | 52.4 |
| aliked+ratio0.9+plain | 4.6 | 5.7 | 5.8 | 4.2 | 3.1 |
| aliked+ratio0.9+tta4 | 35.4 | 35.0 | 28.3 | 16.5 | 12.1 |
| aliked+ratio0.9+upright | 52.4 | 50.3 | 40.3 | 28.9 | 18.6 |
| aliked_rot+lightglue+plain | 18.9 | 16.8 | 17.8 | 14.5 | 12.5 |
| aliked_rot+lightglue+tta4 | 53.3 | 52.5 | 53.0 | 48.7 | 46.9 |
| aliked_rot+lightglue+upright | 52.5 | 54.8 | 54.8 | 51.3 | 50.8 |
| aliked_rot+ratio0.9+plain | 12.2 | 12.6 | 8.1 | 6.6 | 5.2 |
| aliked_rot+ratio0.9+tta4 | 43.3 | 46.3 | 35.3 | 26.4 | 18.6 |
| aliked_rot+ratio0.9+upright | 45.0 | 44.4 | 38.0 | 28.9 | 25.0 |
| alikedft_rot3+lightglue+plain | 9.2 | 10.0 | 11.5 | 8.9 | 7.3 |
| alikedft_rot3+lightglue+tta4 | 39.6 | 39.5 | 41.8 | 39.6 | 37.3 |
| alikedft_rot3+lightglue+upright | 54.8 | 58.6 | 54.1 | 51.2 | 51.0 |
| alikedft_rot3+ratio0.9+plain | 11.4 | 8.0 | 5.1 | 5.0 | 4.4 |
| alikedft_rot3+ratio0.9+tta4 | 37.7 | 32.3 | 28.8 | 25.5 | 23.5 |
| alikedft_rot3+ratio0.9+upright | 40.8 | 43.5 | 39.4 | 25.2 | 19.6 |
| sift+ratio0.8+plain | 26.7 | 29.0 | 21.5 | 13.5 | 6.4 |

Paired bootstrap of AUC@5 differences (points), MAGSAC++ threshold 0.25 px, 60 pairs, 2000 resamples.

| comparison | difference [95% interval] |
|---|---|
| alikedft_rot3+lightglue+tta4 vs sift+ratio0.8+plain | +10.5 [+0.4, +20.4] |
| alikedft_rot3+ratio0.9+tta4 vs sift+ratio0.8+plain | +3.3 [-7.5, +13.0] |
| aliked_rot+lightglue+tta4 vs sift+ratio0.8+plain | +23.5 [+13.2, +33.4] |
| aliked_rot+ratio0.9+tta4 vs sift+ratio0.8+plain | +17.3 [+8.1, +26.3] |
| aliked+lightglue+tta4 vs sift+ratio0.8+plain | +17.9 [+7.6, +28.2] |
| aliked+ratio0.9+tta4 vs sift+ratio0.8+plain | +6.0 [-3.5, +15.4] |
| alikedft_rot3+lightglue+tta4 vs aliked_rot+lightglue+tta4 | -13.0 [-20.1, -6.2] |
| alikedft_rot3+lightglue+tta4 vs aliked+lightglue+tta4 | -7.4 [-15.6, +0.2] |
| alikedft_rot3+ratio0.9+tta4 vs aliked+ratio0.9+tta4 | -2.7 [-9.2, +3.7] |
| alikedft_rot3+ratio0.9+tta4 vs aliked_rot+ratio0.9+tta4 | -14.0 [-22.3, -5.6] |
| aliked_rot+lightglue+tta4 vs aliked_rot+lightglue+upright | -2.3 [-9.0, +3.7] |
| aliked+lightglue+tta4 vs aliked+lightglue+plain | +36.0 [+27.5, +45.2] |
