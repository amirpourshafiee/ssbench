MegaDepth-1500 subset, 60 pairs, long side 640, 1024 keypoints, MAGSAC++ inlier threshold 0.25 px for every row. Second image rotated by a random angle in [-180, 180] (plain, tta4) or not at all (upright). AUC in %.

| config | AUC@5 [95% CI] | AUC@10 | AUC@20 | matches | rotation picked right |
|---|---|---|---|---|---|
| aliked+lightglue+upright | 58.8 [50.2-66.3] | 73.7 | 84.8 | 341 |  |
| aliked+lightglue+plain | 14.7 [7.9-21.9] | 21.1 | 26.3 | 111 |  |
| aliked+lightglue+tta4 | 46.3 [37.6-53.5] | 65.3 | 78.9 | 305 | 93% |
| aliked+lightglue+steer | 24.3 [16.0-32.2] | 38.9 | 53.8 | 229 | 90% |
| aliked+lightglue+steer2 | 38.9 [29.2-47.5] | 55.9 | 68.2 | 273 | 83% |
| aliked+ratio0.9+upright | 50.0 [41.8-57.2] | 66.8 | 78.8 | 262 |  |
| aliked+ratio0.9+plain | 9.2 [3.0-15.4] | 11.9 | 15.7 | 51 |  |
| aliked+ratio0.9+tta4 | 27.0 [18.3-34.6] | 37.9 | 51.3 | 156 | 92% |
| aliked+ratio0.9+steer | 10.2 [3.7-16.5] | 14.6 | 22.4 | 71 | 83% |
| aliked+ratio0.9+steer2 | 25.4 [16.7-32.9] | 35.4 | 47.1 | 151 | 83% |
| aliked_rot+lightglue+upright | 56.6 [48.6-63.9] | 72.5 | 82.7 | 380 |  |
| aliked_rot+lightglue+plain | 18.7 [11.2-26.5] | 25.2 | 30.6 | 147 |  |
| aliked_rot+lightglue+tta4 | 51.6 [41.9-59.5] | 68.8 | 81.8 | 350 | 87% |
| aliked_rot+lightglue+steer | 42.3 [33.4-50.7] | 61.7 | 76.2 | 293 | 87% |
| aliked_rot+lightglue+steer2 | 51.2 [41.9-60.0] | 67.5 | 79.6 | 344 | 82% |
| aliked_rot+ratio0.9+upright | 48.2 [40.0-56.6] | 63.5 | 73.7 | 268 |  |
| aliked_rot+ratio0.9+plain | 16.4 [9.6-23.8] | 21.7 | 26.8 | 77 |  |
| aliked_rot+ratio0.9+tta4 | 46.6 [38.0-54.9] | 62.8 | 74.1 | 215 | 97% |
| aliked_rot+ratio0.9+steer | 32.0 [23.8-39.8] | 47.4 | 59.4 | 129 | 82% |
| aliked_rot+ratio0.9+steer2 | 41.6 [31.6-49.7] | 58.0 | 70.2 | 199 | 82% |
| alikedft_rot3+lightglue+upright | 54.8 [45.6-62.6] | 70.4 | 82.3 | 325 |  |
| alikedft_rot3+lightglue+plain | 17.6 [10.2-24.6] | 24.4 | 30.1 | 127 |  |
| alikedft_rot3+lightglue+tta4 | 44.7 [35.3-52.0] | 61.9 | 75.6 | 298 | 92% |
| alikedft_rot3+ratio0.9+upright | 41.7 [32.5-50.0] | 56.5 | 68.2 | 229 |  |
| alikedft_rot3+ratio0.9+plain | 15.2 [8.4-22.2] | 20.8 | 24.5 | 66 |  |
| alikedft_rot3+ratio0.9+tta4 | 37.1 [28.8-44.4] | 54.5 | 66.4 | 178 | 92% |
| alikedft_rot4+lightglue+upright | 60.2 [50.6-67.9] | 75.0 | 85.8 | 336 |  |
| alikedft_rot4+lightglue+plain | 20.1 [11.6-28.0] | 25.0 | 29.6 | 129 |  |
| alikedft_rot4+lightglue+tta4 | 46.1 [36.4-54.9] | 61.3 | 75.0 | 305 | 85% |
| alikedft_rot4+lightglue+steer | 25.1 [16.3-32.8] | 38.0 | 54.3 | 240 | 87% |
| alikedft_rot4+ratio0.9+upright | 53.1 [44.8-61.0] | 66.3 | 76.0 | 238 |  |
| alikedft_rot4+ratio0.9+plain | 16.4 [8.8-23.7] | 21.8 | 26.2 | 68 |  |
| alikedft_rot4+ratio0.9+tta4 | 38.2 [28.2-47.1] | 54.4 | 66.9 | 185 | 92% |
| alikedft_rot4+ratio0.9+steer | 19.4 [11.5-26.7] | 28.9 | 39.9 | 97 | 80% |
| alikedhyb_aliked_rot__alikedft_rot4+lightglue+tta4 | 53.0 [42.5-60.6] | 67.6 | 80.0 | 352 | 87% |
| alikedhyb_aliked_rot__alikedft_rot4+ratio0.9+tta4 | 47.0 [37.3-56.1] | 59.5 | 68.3 | 216 | 95% |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 | 54.4 [46.3-62.0] | 70.6 | 81.3 | 346 | 87% |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+steer2 | 53.8 [44.5-61.7] | 68.1 | 77.6 | 334 | 82% |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 | 42.9 [33.8-51.3] | 58.6 | 70.6 | 218 | 95% |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+steer2 | 41.0 [31.4-50.4] | 56.0 | 68.0 | 206 | 82% |
| alikedhyb_alikedft_rot4__aliked_rot+lightglue+tta4 | 50.6 [40.7-59.4] | 66.7 | 79.3 | 296 | 93% |
| alikedhyb_alikedft_rot4__aliked_rot+ratio0.9+tta4 | 32.8 [23.7-42.1] | 46.6 | 61.9 | 178 | 93% |
| alikedms_aliked_rot+lightglue+tta4 | 50.2 [41.3-57.6] | 67.7 | 80.0 | 327 | 92% |
| alikedms_aliked_rot+ratio0.9+tta4 | 44.7 [35.4-54.2] | 59.2 | 74.2 | 183 | 98% |
| sift+ratio0.8+plain | 27.9 [19.2-36.1] | 41.6 | 57.8 | 81 |  |

Paired bootstrap of AUC@5 differences (points), MAGSAC++ threshold 0.25 px, 60 pairs, 2000 resamples.

| comparison | difference [95% interval] |
|---|---|
| aliked_rot+lightglue+steer2 vs aliked_rot+lightglue+tta4 | -0.5 [-5.4, +4.0] |
| aliked_rot+ratio0.9+steer2 vs aliked_rot+ratio0.9+tta4 | -5.0 [-10.0, -0.6] |
| aliked+lightglue+steer2 vs aliked+lightglue+tta4 | -7.4 [-13.5, -2.6] |
| aliked+ratio0.9+steer2 vs aliked+ratio0.9+tta4 | -1.6 [-4.1, -0.0] |
| aliked_rot+lightglue+steer2 vs aliked_rot+lightglue+steer | +8.9 [+0.9, +17.0] |
| aliked+lightglue+steer2 vs aliked+lightglue+steer | +14.6 [+7.1, +22.4] |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+steer2 vs alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 | -0.6 [-3.9, +1.9] |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+steer2 vs alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 | -1.9 [-6.3, +2.0] |
| alikedms_aliked_rot+lightglue+tta4 vs aliked_rot+lightglue+tta4 | -1.5 [-8.9, +6.0] |
| alikedms_aliked_rot+ratio0.9+tta4 vs aliked_rot+ratio0.9+tta4 | -1.9 [-9.4, +6.0] |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 vs aliked_rot+lightglue+tta4 | +2.8 [-4.9, +10.2] |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 vs aliked_rot+ratio0.9+tta4 | -3.7 [-10.2, +2.6] |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 vs alikedhyb_aliked_rot__alikedft_rot4+lightglue+tta4 | +1.4 [-6.8, +9.6] |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 vs alikedhyb_aliked_rot__alikedft_rot4+ratio0.9+tta4 | -4.1 [-12.6, +4.6] |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 vs sift+ratio0.8+plain | +26.5 [+16.9, +35.9] |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 vs sift+ratio0.8+plain | +15.0 [+3.1, +26.9] |
