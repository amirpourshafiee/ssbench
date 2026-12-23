# Sensitivity to match order

MAGSAC++ at 0.25 px, all 1500 pairs, AUC@5 in %. Matches shuffled 5 times per pair (`scripts/match_order.py`). sd is across orders.

| set | config | five orders | mean | sd |
|---|---|---|---|---|
| ScanNet | dash_upright, 2048, ratio 0.9 | 13.7 14.2 14.4 13.5 13.8 | 13.9 | 0.39 |
| ScanNet | dash3d, 2048, ratio 0.8 | 13.7 13.6 13.5 13.8 13.1 | 13.5 | 0.26 |
| ScanNet | aliked, 2048, ratio 0.9 | 12.3 12.0 11.6 12.0 12.0 | 12.0 | 0.25 |
| MegaDepth | dash_upright, 8192, ratio 0.8 | 57.7 58.5 58.0 57.8 57.0 | 57.8 | 0.54 |
| MegaDepth | dash3d, 2048, ratio 0.8 | 55.5 56.3 56.8 55.1 55.0 | 55.7 | 0.79 |
| MegaDepth | aliked, 2048, ratio 0.9 | 55.0 53.9 54.7 54.4 55.4 | 54.7 | 0.58 |

| difference, averaged over orders | points [95% CI] |
|---|---|
| MegaDepth, dash_upright 8192 minus aliked 2048 | +3.1 [+2.2, +4.2] |
| MegaDepth, dash3d 2048 minus aliked 2048 | +1.1 [-0.0, +2.2] |
| ScanNet, dash_upright minus aliked | +1.9 [+1.1, +2.8] |
| ScanNet, dash3d minus aliked | +1.6 [+0.6, +2.4] |
