MegaDepth-1500 subset, 60 pairs, long side 640, 1024 keypoints, MAGSAC++ inlier threshold 0.25 px for every row. Second image rotated by a random angle in [-180, 180] (plain, tta4) or not at all (upright). AUC in %.

| config | AUC@5 [95% CI] | AUC@10 | AUC@20 | matches | rotation picked right |
|---|---|---|---|---|---|
| aliked_rot+lightglue+tta4 | 52.5 [42.8-61.4] | 67.4 | 79.1 | 363 | 87% |
| aliked_rot+lightglue+tta4+refG | 57.1 [48.0-65.8] | 71.5 | 80.5 | 363 |  |
| aliked_rot+lightglue+tta4+refL | 52.5 [42.9-62.0] | 66.6 | 78.9 | 363 |  |
| aliked_rot+ratio0.9+tta4 | 46.3 [36.7-55.7] | 61.7 | 74.4 | 248 | 95% |
| aliked_rot+ratio0.9+tta4+refG | 46.9 [37.3-56.0] | 62.9 | 74.8 | 248 |  |
| aliked_rot+ratio0.9+tta4+refL | 42.8 [33.2-52.7] | 58.2 | 73.4 | 248 |  |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 | 53.7 [44.5-61.5] | 68.1 | 79.2 | 360 | 87% |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4+refG | 51.4 [41.4-61.0] | 67.5 | 79.6 | 360 |  |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4+refL | 52.6 [43.9-61.3] | 70.4 | 83.1 | 360 |  |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 | 40.8 [30.0-49.6] | 56.0 | 70.4 | 247 | 98% |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4+refG | 50.7 [41.2-59.5] | 66.0 | 77.7 | 247 |  |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4+refL | 45.6 [37.0-54.0] | 59.9 | 73.2 | 247 |  |
| sift+ratio0.8+plain | 29.0 [20.1-38.8] | 43.0 | 56.9 | 94 |  |
| sift+ratio0.8+plain+refG | 29.5 [20.6-37.4] | 44.8 | 58.5 | 94 |  |
| sift+ratio0.8+plain+refL | 26.8 [18.5-35.0] | 41.5 | 54.7 | 94 |  |

AUC@5 (%) by MAGSAC++ inlier threshold in px

| config | 0.125 | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|
| aliked_rot+lightglue+tta4 | 53.3 | 52.5 | 53.0 | 48.7 | 46.9 |
| aliked_rot+lightglue+tta4+refG | 54.7 | 57.1 | 51.6 | 46.1 | 45.1 |
| aliked_rot+lightglue+tta4+refL | 56.6 | 52.5 | 50.7 | 44.2 | 46.2 |
| aliked_rot+ratio0.9+tta4 | 43.3 | 46.3 | 35.3 | 26.4 | 18.6 |
| aliked_rot+ratio0.9+tta4+refG | 47.9 | 46.9 | 38.0 | 28.6 | 16.8 |
| aliked_rot+ratio0.9+tta4+refL | 45.7 | 42.8 | 41.9 | 25.8 | 19.6 |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 | 47.9 | 53.7 | 53.4 | 51.7 | 47.6 |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4+refG | 54.3 | 51.4 | 51.0 | 50.0 | 47.6 |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4+refL | 51.9 | 52.6 | 50.6 | 49.6 | 46.1 |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 | 44.9 | 40.8 | 42.1 | 36.0 | 19.1 |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4+refG | 54.4 | 50.7 | 46.0 | 33.8 | 21.0 |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4+refL | 50.4 | 45.6 | 33.1 | 29.9 | 23.3 |
| sift+ratio0.8+plain | 26.7 | 29.0 | 21.5 | 13.5 | 6.4 |
| sift+ratio0.8+plain+refG | 29.3 | 29.5 | 20.8 | 13.7 | 7.0 |
| sift+ratio0.8+plain+refL | 25.0 | 26.8 | 20.2 | 10.4 | 6.0 |

Paired bootstrap of AUC@5 differences (points), MAGSAC++ threshold 0.25 px, 60 pairs, 2000 resamples.

| comparison | difference [95% interval] |
|---|---|
| aliked_rot+lightglue+tta4+refG vs aliked_rot+lightglue+tta4 | +4.6 [+0.5, +9.5] |
| aliked_rot+lightglue+tta4+refL vs aliked_rot+lightglue+tta4 | +0.1 [-5.8, +6.6] |
| aliked_rot+ratio0.9+tta4+refG vs aliked_rot+ratio0.9+tta4 | +0.6 [-6.2, +7.3] |
| aliked_rot+ratio0.9+tta4+refL vs aliked_rot+ratio0.9+tta4 | -3.5 [-10.3, +2.9] |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4+refG vs alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 | -2.3 [-9.8, +4.9] |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4+refL vs alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 | -1.1 [-8.2, +5.9] |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4+refG vs alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 | +9.9 [+1.8, +18.6] |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4+refL vs alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 | +4.8 [-1.8, +11.9] |
| sift+ratio0.8+plain+refG vs sift+ratio0.8+plain | +0.4 [-6.8, +7.5] |
| sift+ratio0.8+plain+refL vs sift+ratio0.8+plain | -2.2 [-9.5, +4.3] |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4+refG vs sift+ratio0.8+plain+refG | +21.9 [+12.8, +31.0] |
