# DASH on rotated and strongly zoomed pairs

MegaDepth-1500 subset, 60 pairs, long side 640, 1024 keypoints, MAGSAC++ inlier threshold 0.25 px for every row. Second image rotated by a random angle in [-180, 180] (plain, tta4) or not at all (upright). AUC in %.

| config | AUC@5 [95% CI] | AUC@10 | AUC@20 | matches | rotation picked right |
|---|---|---|---|---|---|
| dash+ratio0.9+plain | 34.0 [24.3-43.0] | 48.9 | 63.7 | 138 |  |
| sift+ratio0.8+plain | 27.9 [19.2-36.1] | 41.6 | 57.8 | 81 |  |

AUC@5 (%) by MAGSAC++ inlier threshold in px

| config | 0.125 | 0.25 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|
| dash+ratio0.9+plain | 40.6 | 34.0 | 28.6 | 21.7 | 16.3 |
| sift+ratio0.8+plain | 31.0 | 27.9 | 19.5 | 15.8 | 11.0 |

## Against the stored results, same 60 pairs

Paired bootstrap of AUC@5 differences (points), MAGSAC++ threshold 0.25 px, 60 pairs, 2000 resamples.

| comparison | difference [95% interval] |
|---|---|
| dash+ratio0.9+plain vs sift+ratio0.8+plain | +6.1 [-3.8, +16.2] |
| dash+ratio0.9+plain vs aliked+lightglue+plain | +19.3 [+9.9, +29.4] |
| dash+ratio0.9+plain vs aliked+ratio0.9+tta4 | +7.0 [-5.1, +19.6] |
| dash+ratio0.9+plain vs aliked_rot+ratio0.9+tta4 | -12.6 [-23.2, -1.3] |
| dash+ratio0.9+plain vs aliked+lightglue+tta4 | -12.3 [-24.2, -0.7] |
| dash+ratio0.9+plain vs aliked_rot+lightglue+tta4 | -17.6 [-27.9, -7.8] |
| dash+ratio0.9+plain vs alikedhyb_aliked_rot__alikedft_rot5+lightglue+steer2 | -19.9 [-30.8, -8.5] |

## Zoom of 2x to 4x, synthetic

Synthetic pairs (40): share of pairs with mean corner error <= 5 px (MAGSAC++, 3 px threshold).

| config | overall [95% CI] | scale | rotation picked right |
|---|---|---|---|
| sift+ratio0.8+plain | 88 [78-98] | 88 |  |
| dash+ratio0.9+plain | 85 [72-95] | 85 |  |

Paired bootstrap of success-rate differences (points, corner error <= 5 px), 4000 resamples.

| comparison | overall | scale |
|---|---|---|
| dash+ratio0.9+plain vs sift+ratio0.8+plain | -2.5 [-12.5, +5.0] | -2.5 [-10.0, +5.0] |
