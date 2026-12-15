MegaDepth-1500 subset, 60 pairs, long side 640, 1024 keypoints, MAGSAC++. Second image rotated by a random angle in [-180, 180] (plain, tta4) or not at all (upright). AUC in %; each row uses its best of the pixel thresholds (tuned on the test pairs, for every row alike).

| config | thr px | AUC@5 [95% CI] | AUC@10 | AUC@20 | matches | rotation picked right |
|---|---|---|---|---|---|---|
| aliked_rot+lightglue+plain | 0.5 | 21.5 [13.3-29.6] | 28.3 | 32.6 | 159 |  |
| aliked_rot+lightglue+tta4 | 0.5 | 48.2 [38.6-57.4] | 66.7 | 81.2 | 364 | 88% |
| aliked_rot+ratio0.9+plain | 0.5 | 16.1 [9.4-23.8] | 23.1 | 29.1 | 94 |  |
| aliked_rot+ratio0.9+tta4 | 0.5 | 40.7 [32.1-49.5] | 55.8 | 68.9 | 240 | 98% |
| alikedft_rot4+lightglue+plain | 0.5 | 18.1 [10.3-26.1] | 24.7 | 30.6 | 138 |  |
| alikedft_rot4+lightglue+tta4 | 0.5 | 47.8 [39.7-57.5] | 64.3 | 78.8 | 314 | 87% |
| alikedft_rot4+ratio0.9+plain | 0.5 | 12.8 [6.1-19.2] | 19.6 | 24.9 | 75 |  |
| alikedft_rot4+ratio0.9+tta4 | 0.5 | 35.2 [26.1-44.4] | 50.9 | 65.0 | 197 | 97% |
| sift+ratio0.8+plain | 0.5 | 24.1 [16.7-31.3] | 39.4 | 56.8 | 93 |  |
