MegaDepth-1500 subset, 60 pairs, long side 640, 1024 keypoints, MAGSAC++. Second image rotated by a random angle in [-180, 180] (plain, tta4) or not at all (upright). AUC in %; each row uses its best of the pixel thresholds (tuned on the test pairs, for every row alike).

| config | thr px | AUC@5 [95% CI] | AUC@10 | AUC@20 | matches | rotation picked right |
|---|---|---|---|---|---|---|
| aliked+lightglue+upright | 0.5 | 54.7 [46.5-63.0] | 71.3 | 83.4 | 350 |  |
| aliked+lightglue+plain | 0.5 | 8.7 [3.8-14.8] | 12.0 | 15.1 | 79 |  |
| aliked+lightglue+tta4 | 0.5 | 45.6 [37.3-53.9] | 63.1 | 77.1 | 314 | 97% |
| aliked+ratio0.9+upright | 0.5 | 40.3 [31.3-48.4] | 58.3 | 71.2 | 291 |  |
| aliked+ratio0.9+plain | 0.5 | 5.8 [1.5-10.9] | 7.8 | 9.6 | 30 |  |
| aliked+ratio0.9+tta4 | 0.5 | 28.3 [20.1-37.9] | 42.1 | 56.5 | 174 | 100% |
| aliked_rot+lightglue+upright | 0.5 | 54.8 [44.4-63.8] | 67.8 | 79.1 | 395 |  |
| aliked_rot+lightglue+plain | 0.5 | 17.8 [10.2-25.8] | 24.1 | 27.9 | 140 |  |
| aliked_rot+lightglue+tta4 | 0.5 | 53.0 [43.7-61.0] | 68.9 | 79.5 | 363 | 87% |
| aliked_rot+ratio0.9+upright | 0.5 | 38.0 [28.5-47.1] | 57.4 | 72.6 | 301 |  |
| aliked_rot+ratio0.9+plain | 0.5 | 8.1 [3.5-13.4] | 13.6 | 20.6 | 59 |  |
| aliked_rot+ratio0.9+tta4 | 0.5 | 35.3 [26.8-43.1] | 54.7 | 71.7 | 248 | 95% |
| alikedft_rot3+lightglue+upright | 0.5 | 54.1 [45.1-63.3] | 71.0 | 82.5 | 329 |  |
| alikedft_rot3+lightglue+plain | 0.5 | 11.5 [5.9-18.3] | 17.1 | 22.6 | 115 |  |
| alikedft_rot3+lightglue+tta4 | 0.5 | 41.8 [32.1-51.3] | 59.3 | 73.7 | 301 | 82% |
| alikedft_rot3+ratio0.9+upright | 0.5 | 39.4 [31.1-47.5] | 56.9 | 70.6 | 255 |  |
| alikedft_rot3+ratio0.9+plain | 0.5 | 5.1 [2.2-8.9] | 9.5 | 14.8 | 46 |  |
| alikedft_rot3+ratio0.9+tta4 | 0.5 | 28.8 [21.1-36.9] | 49.0 | 65.3 | 202 | 98% |
| sift+ratio0.8+plain | 0.5 | 21.5 [14.0-28.6] | 37.1 | 51.4 | 94 |  |
