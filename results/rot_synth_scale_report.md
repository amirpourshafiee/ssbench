Synthetic pairs (40): share of pairs with mean corner error <= 5 px (MAGSAC++, 3 px threshold).

| config | overall [95% CI] | scale | rotation picked right |
|---|---|---|---|
| sift+ratio0.8+plain | 88 [78-98] | 88 |  |
| alikedms_aliked+lightglue+tta4 | 68 [50-80] | 68 |  |
| alikedms_aliked+lightglue+plain | 68 [50-80] | 68 |  |
| aliked+lightglue+tta4 | 68 [52-80] | 68 |  |
| aliked+lightglue+plain | 68 [52-80] | 68 |  |
| alikedms_aliked+ratio0.9+tta4 | 65 [50-80] | 65 |  |
| alikedms_aliked+ratio0.9+plain | 65 [50-80] | 65 |  |
| alikedms_aliked_rot+lightglue+tta4 | 57 [42-72] | 57 |  |
| alikedms_aliked_rot+lightglue+plain | 57 [42-72] | 57 |  |
| alikedms_aliked_rot+ratio0.9+tta4 | 52 [38-68] | 52 |  |
| alikedms_aliked_rot+ratio0.9+plain | 52 [38-68] | 52 |  |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 | 52 [38-68] | 52 |  |
| aliked_rot+lightglue+tta4 | 50 [35-65] | 50 |  |
| aliked_rot+lightglue+plain | 50 [35-65] | 50 |  |
| aliked+ratio0.9+tta4 | 50 [35-65] | 50 |  |
| aliked+ratio0.9+plain | 50 [35-65] | 50 |  |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 | 42 [28-57] | 42 |  |
| aliked_rot+ratio0.9+tta4 | 20 [8-32] | 20 |  |
| aliked_rot+ratio0.9+plain | 20 [8-32] | 20 |  |

Paired bootstrap of success-rate differences (points, corner error <= 5 px), 4000 resamples.

| comparison | overall | scale |
|---|---|---|
| alikedms_aliked+lightglue+tta4 vs aliked+lightglue+tta4 | +0.0 [-12.5, +12.5] | +0.0 [-12.5, +12.5] |
| alikedms_aliked+ratio0.9+tta4 vs aliked+ratio0.9+tta4 | +15.0 [+2.5, +27.5] | +15.0 [+2.5, +27.5] |
| alikedms_aliked_rot+lightglue+tta4 vs aliked_rot+lightglue+tta4 | +7.5 [+0.0, +15.0] | +7.5 [+0.0, +15.0] |
| alikedms_aliked_rot+ratio0.9+tta4 vs aliked_rot+ratio0.9+tta4 | +32.5 [+17.5, +47.5] | +32.5 [+17.5, +47.5] |
| alikedms_aliked+lightglue+tta4 vs sift+ratio0.8+plain | -20.0 [-35.0, -5.0] | -20.0 [-35.0, -5.0] |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 vs aliked_rot+lightglue+tta4 | +2.5 [+0.0, +7.5] | +2.5 [+0.0, +7.5] |
| alikedhyb_aliked_rot__alikedft_rot5+ratio0.9+tta4 vs aliked_rot+ratio0.9+tta4 | +22.5 [+10.0, +37.5] | +22.5 [+10.0, +35.0] |
| alikedhyb_aliked_rot__alikedft_rot5+lightglue+tta4 vs sift+ratio0.8+plain | -35.0 [-50.0, -22.5] | -35.0 [-50.0, -20.0] |
