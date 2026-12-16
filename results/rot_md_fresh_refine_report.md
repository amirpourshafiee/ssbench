MegaDepth-1500 subset, 60 pairs, long side 640, 1024 keypoints, MAGSAC++ inlier threshold 0.25 px for every row. Second image rotated by a random angle in [-180, 180] (plain, tta4) or not at all (upright). AUC in %.

| config | AUC@5 [95% CI] | AUC@10 | AUC@20 | matches | rotation picked right |
|---|---|---|---|---|---|
| aliked_rot+lightglue+tta4 | 51.6 [41.9-59.5] | 68.8 | 81.8 | 350 | 87% |
| aliked_rot+lightglue+tta4+refG | 52.0 [43.4-59.6] | 69.7 | 81.0 | 350 |  |
| aliked_rot+lightglue+tta4+refL | 47.5 [38.2-55.2] | 66.0 | 79.6 | 350 |  |
| aliked_rot+ratio0.9+tta4 | 46.6 [38.0-54.9] | 62.8 | 74.1 | 215 | 97% |
| aliked_rot+ratio0.9+tta4+refG | 44.5 [35.4-52.6] | 58.8 | 71.5 | 215 |  |
| aliked_rot+ratio0.9+tta4+refL | 45.6 [36.9-53.9] | 60.3 | 71.3 | 215 |  |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 | 54.4 [46.3-62.0] | 70.6 | 81.3 | 346 | 87% |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4+refG | 50.7 [42.3-58.3] | 69.0 | 82.6 | 346 |  |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4+refL | 51.6 [42.2-59.8] | 68.3 | 82.1 | 346 |  |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 | 42.9 [33.8-51.3] | 58.6 | 70.6 | 218 | 95% |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4+refG | 44.5 [35.0-52.4] | 60.6 | 72.8 | 218 |  |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4+refL | 41.6 [32.2-50.1] | 57.5 | 69.7 | 218 |  |
| sift+ratio0.8+plain | 27.9 [19.2-36.1] | 41.6 | 57.8 | 81 |  |
| sift+ratio0.8+plain+refG | 29.2 [19.9-37.9] | 41.9 | 56.2 | 81 |  |
| sift+ratio0.8+plain+refL | 28.3 [19.5-37.3] | 38.9 | 51.7 | 81 |  |

AUC@5 (%) by MAGSAC++ inlier threshold in px

| config | 0.125 | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|
| aliked_rot+lightglue+tta4 | 52.1 | 51.6 | 48.2 | 45.1 | 44.7 |
| aliked_rot+lightglue+tta4+refG | 50.1 | 52.0 | 47.7 | 44.5 | 43.9 |
| aliked_rot+lightglue+tta4+refL | 51.4 | 47.5 | 49.6 | 43.0 | 41.3 |
| aliked_rot+ratio0.9+tta4 | 44.6 | 46.6 | 41.3 | 28.7 | 19.5 |
| aliked_rot+ratio0.9+tta4+refG | 50.8 | 44.5 | 38.7 | 26.7 | 14.7 |
| aliked_rot+ratio0.9+tta4+refL | 47.0 | 45.6 | 38.6 | 28.4 | 17.9 |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 | 50.3 | 54.4 | 48.9 | 46.7 | 45.2 |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4+refG | 52.1 | 50.7 | 46.8 | 45.7 | 45.0 |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4+refL | 51.9 | 51.6 | 48.9 | 46.1 | 44.6 |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 | 40.6 | 42.9 | 36.0 | 29.0 | 14.7 |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4+refG | 48.8 | 44.5 | 39.4 | 28.2 | 16.5 |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4+refL | 49.6 | 41.6 | 35.8 | 21.5 | 16.3 |
| sift+ratio0.8+plain | 31.0 | 27.9 | 19.5 | 15.8 | 11.0 |
| sift+ratio0.8+plain+refG | 30.3 | 29.2 | 22.4 | 11.6 | 4.4 |
| sift+ratio0.8+plain+refL | 27.7 | 28.3 | 22.2 | 13.2 | 9.1 |

Paired bootstrap of AUC@5 differences (points), MAGSAC++ threshold 0.25 px, 60 pairs, 2000 resamples.

| comparison | difference [95% interval] |
|---|---|
| aliked_rot+lightglue+tta4+refG vs aliked_rot+lightglue+tta4 | +0.3 [-4.1, +5.3] |
| aliked_rot+lightglue+tta4+refL vs aliked_rot+lightglue+tta4 | -4.1 [-8.9, +0.6] |
| aliked_rot+ratio0.9+tta4+refG vs aliked_rot+ratio0.9+tta4 | -2.1 [-8.7, +4.5] |
| aliked_rot+ratio0.9+tta4+refL vs aliked_rot+ratio0.9+tta4 | -1.0 [-6.4, +4.4] |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4+refG vs alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 | -3.7 [-11.7, +4.6] |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4+refL vs alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 | -2.8 [-10.8, +4.9] |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4+refG vs alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 | +1.7 [-5.8, +9.0] |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4+refL vs alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 | -1.2 [-9.1, +6.8] |
| sift+ratio0.8+plain+refG vs sift+ratio0.8+plain | +1.3 [-5.3, +8.2] |
| sift+ratio0.8+plain+refL vs sift+ratio0.8+plain | +0.4 [-6.2, +6.6] |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4+refG vs sift+ratio0.8+plain+refG | +21.6 [+10.7, +32.3] |
