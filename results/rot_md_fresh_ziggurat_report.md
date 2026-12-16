MegaDepth-1500 subset, 60 pairs, long side 640, 1024 keypoints, MAGSAC++ inlier threshold 0.25 px for every row. Second image rotated by a random angle in [-180, 180] (plain, tta4) or not at all (upright). AUC in %.

| config | AUC@5 [95% CI] | AUC@10 | AUC@20 | matches | rotation picked right |
|---|---|---|---|---|---|
| aliked+lightglue+upright | 58.8 [50.2-66.3] | 73.7 | 84.8 | 341 |  |
| aliked+lightglue+plain | 14.7 [7.9-21.9] | 21.1 | 26.3 | 111 |  |
| aliked+lightglue+tta4 | 46.3 [37.6-53.5] | 65.3 | 78.9 | 305 | 93% |
| aliked+ratio0.9+upright | 50.0 [41.8-57.2] | 66.8 | 78.8 | 262 |  |
| aliked+ratio0.9+plain | 9.2 [3.0-15.4] | 11.9 | 15.7 | 51 |  |
| aliked+ratio0.9+tta4 | 27.0 [18.3-34.6] | 37.9 | 51.3 | 156 | 92% |
| aliked_rot+lightglue+upright | 56.6 [48.6-63.9] | 72.5 | 82.7 | 380 |  |
| aliked_rot+lightglue+plain | 18.7 [11.2-26.5] | 25.2 | 30.6 | 147 |  |
| aliked_rot+lightglue+tta4 | 51.6 [41.9-59.5] | 68.8 | 81.8 | 350 | 87% |
| aliked_rot+ratio0.9+upright | 48.2 [40.0-56.6] | 63.5 | 73.7 | 268 |  |
| aliked_rot+ratio0.9+plain | 16.4 [9.6-23.8] | 21.7 | 26.8 | 77 |  |
| aliked_rot+ratio0.9+tta4 | 46.6 [38.0-54.9] | 62.8 | 74.1 | 215 | 97% |
| alikedft_rot3+lightglue+upright | 54.8 [45.6-62.6] | 70.4 | 82.3 | 325 |  |
| alikedft_rot3+lightglue+plain | 17.6 [10.2-24.6] | 24.4 | 30.1 | 127 |  |
| alikedft_rot3+lightglue+tta4 | 44.7 [35.3-52.0] | 61.9 | 75.6 | 298 | 92% |
| alikedft_rot3+ratio0.9+upright | 41.7 [32.5-50.0] | 56.5 | 68.2 | 229 |  |
| alikedft_rot3+ratio0.9+plain | 15.2 [8.4-22.2] | 20.8 | 24.5 | 66 |  |
| alikedft_rot3+ratio0.9+tta4 | 37.1 [28.8-44.4] | 54.5 | 66.4 | 178 | 92% |
| alikedft_rot4+lightglue+upright | 60.2 [50.6-67.9] | 75.0 | 85.8 | 336 |  |
| alikedft_rot4+lightglue+plain | 20.1 [11.6-28.0] | 25.0 | 29.6 | 129 |  |
| alikedft_rot4+lightglue+tta4 | 46.1 [36.4-54.9] | 61.3 | 75.0 | 305 | 85% |
| alikedft_rot4+ratio0.9+upright | 53.1 [44.8-61.0] | 66.3 | 76.0 | 238 |  |
| alikedft_rot4+ratio0.9+plain | 16.4 [8.8-23.7] | 21.8 | 26.2 | 68 |  |
| alikedft_rot4+ratio0.9+tta4 | 38.2 [28.2-47.1] | 54.4 | 66.9 | 185 | 92% |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 | 54.4 [46.3-62.0] | 70.6 | 81.3 | 346 | 87% |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+steer2 | 53.8 [44.5-61.7] | 68.1 | 77.6 | 334 | 82% |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 | 42.9 [33.8-51.3] | 58.6 | 70.6 | 218 | 95% |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+steer2 | 41.0 [31.4-50.4] | 56.0 | 68.0 | 206 | 82% |
| alikedzig_c4__alikedft_rot5+lightglue+tta4 | 47.5 [38.6-55.2] | 63.7 | 76.1 | 292 | 85% |
| alikedzig_c4__alikedft_rot5+ratio0.9+tta4 | 39.3 [30.6-47.5] | 56.8 | 69.4 | 192 | 97% |
| alikedzig_c4sub__alikedft_rot5+lightglue+tta4 | 49.4 [39.7-57.2] | 67.0 | 80.3 | 294 | 82% |
| alikedzig_c4sub__alikedft_rot5+ratio0.9+tta4 | 41.8 [32.4-50.2] | 57.1 | 69.4 | 193 | 95% |
| alikedzig_full__alikedft_rot5+lightglue+tta4 | 47.8 [39.2-55.4] | 64.5 | 77.4 | 286 | 83% |
| alikedzig_full__alikedft_rot5+ratio0.9+tta4 | 39.6 [31.1-48.2] | 57.2 | 72.7 | 200 | 97% |
| sift+ratio0.8+plain | 27.9 [19.2-36.1] | 41.6 | 57.8 | 81 |  |

AUC@5 (%) by MAGSAC++ inlier threshold in px

| config | 0.125 | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|
| aliked+lightglue+plain | 14.7 | 14.7 | 13.4 | 13.6 | 13.6 |
| aliked+lightglue+tta4 | 44.8 | 46.3 | 44.1 | 46.5 | 42.8 |
| aliked+lightglue+upright | 58.5 | 58.8 | 59.9 | 58.6 | 55.2 |
| aliked+ratio0.9+plain | 9.2 | 9.2 | 8.6 | 6.7 | 3.8 |
| aliked+ratio0.9+tta4 | 27.4 | 27.0 | 24.6 | 22.8 | 10.9 |
| aliked+ratio0.9+upright | 55.4 | 50.0 | 47.3 | 31.7 | 16.1 |
| aliked_rot+lightglue+plain | 20.3 | 18.7 | 16.2 | 15.1 | 15.5 |
| aliked_rot+lightglue+tta4 | 52.1 | 51.6 | 48.2 | 45.1 | 44.7 |
| aliked_rot+lightglue+upright | 57.5 | 56.6 | 55.2 | 51.7 | 52.6 |
| aliked_rot+ratio0.9+plain | 16.4 | 16.4 | 15.0 | 9.7 | 5.7 |
| aliked_rot+ratio0.9+tta4 | 44.6 | 46.6 | 41.3 | 28.7 | 19.5 |
| aliked_rot+ratio0.9+upright | 47.0 | 48.2 | 41.3 | 28.7 | 20.4 |
| alikedft_rot3+lightglue+plain | 17.8 | 17.6 | 18.7 | 17.4 | 16.7 |
| alikedft_rot3+lightglue+tta4 | 48.8 | 44.7 | 46.4 | 43.0 | 39.2 |
| alikedft_rot3+lightglue+upright | 56.1 | 54.8 | 56.8 | 52.7 | 50.5 |
| alikedft_rot3+ratio0.9+plain | 14.6 | 15.2 | 15.4 | 11.2 | 8.6 |
| alikedft_rot3+ratio0.9+tta4 | 35.9 | 37.1 | 37.3 | 25.3 | 21.0 |
| alikedft_rot3+ratio0.9+upright | 40.2 | 41.7 | 38.8 | 28.5 | 22.4 |
| alikedft_rot4+lightglue+plain | 20.7 | 20.1 | 18.5 | 17.3 | 17.0 |
| alikedft_rot4+lightglue+tta4 | 45.1 | 46.1 | 45.3 | 40.9 | 38.9 |
| alikedft_rot4+lightglue+upright | 56.8 | 60.2 | 58.7 | 52.4 | 50.7 |
| alikedft_rot4+ratio0.9+plain | 16.2 | 16.4 | 13.2 | 14.9 | 10.1 |
| alikedft_rot4+ratio0.9+tta4 | 38.7 | 38.2 | 30.2 | 27.9 | 17.5 |
| alikedft_rot4+ratio0.9+upright | 49.1 | 53.1 | 46.8 | 28.5 | 24.8 |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+steer2 | 52.2 | 53.8 | 49.7 | 45.7 | 43.5 |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 | 50.3 | 54.4 | 48.9 | 46.7 | 45.2 |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+steer2 | 38.9 | 41.0 | 32.7 | 25.6 | 14.7 |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 | 40.6 | 42.9 | 36.0 | 29.0 | 14.7 |
| alikedzig_c4__alikedft_rot5+lightglue+tta4 | 43.7 | 47.5 | 46.3 | 41.2 | 39.4 |
| alikedzig_c4__alikedft_rot5+ratio0.9+tta4 | 35.0 | 39.3 | 41.2 | 26.6 | 17.3 |
| alikedzig_c4sub__alikedft_rot5+lightglue+tta4 | 51.7 | 49.4 | 47.5 | 45.4 | 38.7 |
| alikedzig_c4sub__alikedft_rot5+ratio0.9+tta4 | 46.5 | 41.8 | 31.7 | 24.3 | 21.4 |
| alikedzig_full__alikedft_rot5+lightglue+tta4 | 47.6 | 47.8 | 47.0 | 42.6 | 37.0 |
| alikedzig_full__alikedft_rot5+ratio0.9+tta4 | 39.2 | 39.6 | 36.6 | 22.5 | 12.1 |
| sift+ratio0.8+plain | 31.0 | 27.9 | 19.5 | 15.8 | 11.0 |

Paired bootstrap of AUC@5 differences (points), MAGSAC++ threshold 0.25 px, 60 pairs, 2000 resamples.

| comparison | difference [95% interval] |
|---|---|
| alikedzig_c4__alikedft_rot5+lightglue+tta4 vs alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 | -6.9 [-15.0, +1.5] |
| alikedzig_c4__alikedft_rot5+ratio0.9+tta4 vs alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 | -3.6 [-10.1, +3.5] |
| alikedzig_c4sub__alikedft_rot5+lightglue+tta4 vs alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 | -5.0 [-12.4, +1.9] |
| alikedzig_c4sub__alikedft_rot5+ratio0.9+tta4 vs alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 | -1.1 [-7.3, +5.5] |
| alikedzig_full__alikedft_rot5+lightglue+tta4 vs alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 | -6.6 [-15.6, +2.4] |
| alikedzig_full__alikedft_rot5+ratio0.9+tta4 vs alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 | -3.3 [-11.9, +5.0] |
