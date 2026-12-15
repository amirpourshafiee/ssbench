Paired bootstrap of AUC@5 differences (MAGSAC++, threshold chosen out of sample, 1500 pairs, 2000 resamples)

| comparison | AUC@5 difference [95% CI] | |
|---|---|---|
| LightGlue vs ratio test, RootSIFT | +15.0 [+13.2, +16.8] | separable |
| RootSIFT vs SIFT, ratio test | +4.3 [+2.7, +5.9] | separable |
| ALIKED (ratio 0.9) vs RootSIFT (ratio 0.8) | +13.8 [+11.7, +15.9] | separable |
| DISK vs RootSIFT, ratio 0.8 | +6.5 [+4.5, +8.7] | separable |
| ALIKED vs RootSIFT, LightGlue | +7.6 [+5.9, +9.3] | separable |
| DISK vs RootSIFT, LightGlue | +2.4 [+0.7, +4.1] | separable |
| ALIKED vs DISK, LightGlue | +5.2 [+3.9, +6.4] | separable |
| LightGlue vs ratio 0.9, ALIKED | +8.9 [+7.5, +10.3] | separable |
| best learned stack vs plain SIFT | +27.0 [+24.9, +29.1] | separable |

Independent cross-check of the AUC code (exact step-function integral vs protocol trapezoid), AUC@5 in %:

| config | protocol | step function |
|---|---|---|
| aliked+lightglue | 63.5 | 63.4 |
| disk+lightglue | 58.3 | 58.3 |
| rootsift+lightglue | 55.9 | 55.8 |
| aliked+ratio0.9 | 54.6 | 54.6 |
| disk+ratio0.8 | 47.4 | 47.3 |
| rootsift+ratio0.8 | 40.8 | 40.8 |
| sift+ratio0.8 | 36.5 | 36.5 |

AUC@5 by scene (%):

| config | scene 0015 (n=600) | scene 0022 (n=900) |
|---|---|---|
| aliked+lightglue | 74.7 | 56.0 |
| disk+lightglue | 70.9 | 49.9 |
| rootsift+lightglue | 58.3 | 54.3 |
| aliked+ratio0.9 | 66.7 | 46.6 |
| disk+ratio0.8 | 59.0 | 39.7 |
| rootsift+ratio0.8 | 41.9 | 40.2 |
| sift+ratio0.8 | 38.3 | 35.4 |
