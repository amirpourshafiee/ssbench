## adalam_md1500.json: 1500 pairs, 3 match orders

| features | ratio test: AUC@5 / 10 / 20 | AdaLAM: AUC@5 / 10 / 20 | gain at 5 [95%] | matches |
|---|---|---|---|---|
| dash_upright_1600_8192 | 58.1 / 73.0 / 83.7 | 60.9 / 75.3 / 85.3 | +2.8 [+2.0, +3.7] | 687 to 1105 |
| aliked_1600_2048 | 54.5 / 68.6 / 78.9 | 54.8 / 68.5 / 78.8 | +0.2 [-0.6, +1.1] | 564 to 644 |
| dash3d_1600_2048 | 56.2 / 70.7 / 81.4 | 57.0 / 72.0 / 82.7 | +0.9 [-0.2, +1.9] | 211 to 299 |
| rootsift_1600_2048 | 40.8 / 55.5 / 67.8 | 44.4 / 58.7 / 69.6 | +3.5 [+2.5, +4.6] | 121 to 118 |

DASH with AdaLAM against ALIKED's best score under any setting here (picked on these pairs, which favours ALIKED), AUC@5:

- dash_upright_1600_8192 minus aliked_1600_2048, ratio 0.8: +6.1 [+4.9, +7.2]
- dash3d_1600_2048 minus aliked_1600_2048, ratio 0.8: +2.2 [+1.0, +3.4]

All variants, AUC@5: dash_upright_1600_8192|ratio 0.8 58.1; dash_upright_1600_8192|ratio 0.9 55.0; dash_upright_1600_8192|adalam mutual 60.9; aliked_1600_2048|ratio 0.8 54.8; aliked_1600_2048|ratio 0.9 54.5; aliked_1600_2048|adalam mutual 54.8; dash3d_1600_2048|ratio 0.8 56.2; dash3d_1600_2048|ratio 0.9 53.7; dash3d_1600_2048|adalam mutual 57.0; rootsift_1600_2048|ratio 0.8 40.8; rootsift_1600_2048|ratio 0.9 31.3; rootsift_1600_2048|adalam mutual 44.4

## adalam_md0022.json: 900 pairs, 3 match orders

| features | ratio test: AUC@5 / 10 / 20 | AdaLAM: AUC@5 / 10 / 20 | gain at 5 [95%] | matches |
|---|---|---|---|---|
| dash_upright_1600_8192 | 52.9 / 68.6 / 80.5 | 55.6 / 71.0 / 82.2 | +2.8 [+1.5, +3.9] | 804 to 1238 |
| aliked_1600_2048 | 47.3 / 62.6 / 74.5 | 46.5 / 61.7 / 73.7 | -0.8 [-2.0, +0.4] | 594 to 712 |
| dash3d_1600_2048 | 52.0 / 67.8 / 79.6 | 52.9 / 68.7 / 80.3 | +0.9 [-0.3, +2.3] | 269 to 370 |
| dash3d_1600_8192 | 52.0 / 68.1 / 80.3 | 53.8 / 69.6 / 81.1 | +1.8 [+0.7, +2.9] | 805 to 1272 |
| aliked_low_1600_8192 | 46.4 / 61.6 / 73.9 | 45.4 / 60.8 / 72.8 | -1.0 [-2.2, +0.2] | 1454 to 2222 |
| rootsift_1600_2048 | 40.0 / 56.1 / 69.5 | 44.5 / 60.1 / 71.7 | +4.5 [+3.3, +5.8] | 158 to 168 |

DASH with AdaLAM against ALIKED's best score under any setting here (picked on these pairs, which favours ALIKED), AUC@5:

- dash_upright_1600_8192 minus aliked_1600_2048, ratio 0.8: +7.5 [+5.8, +9.1]
- dash3d_1600_2048 minus aliked_1600_2048, ratio 0.8: +4.8 [+3.1, +6.3]
- dash3d_1600_8192 minus aliked_1600_2048, ratio 0.8: +5.6 [+4.1, +7.3]

All variants, AUC@5: dash_upright_1600_8192|ratio 0.8 52.9; dash_upright_1600_8192|ratio 0.9 49.6; dash_upright_1600_8192|adalam 53.3; dash_upright_1600_8192|adalam mutual 55.6; aliked_1600_2048|ratio 0.8 48.1; aliked_1600_2048|ratio 0.9 47.3; aliked_1600_2048|adalam 41.2; aliked_1600_2048|adalam mutual 46.5; dash3d_1600_2048|ratio 0.8 52.0; dash3d_1600_2048|ratio 0.9 49.4; dash3d_1600_2048|adalam 51.3; dash3d_1600_2048|adalam mutual 52.9; dash3d_1600_8192|ratio 0.8 52.0; dash3d_1600_8192|ratio 0.9 48.1; dash3d_1600_8192|adalam 51.7; dash3d_1600_8192|adalam mutual 53.8; aliked_low_1600_8192|ratio 0.8 47.3; aliked_low_1600_8192|ratio 0.9 46.4; aliked_low_1600_8192|adalam 41.6; aliked_low_1600_8192|adalam mutual 45.4; rootsift_1600_2048|ratio 0.8 40.0; rootsift_1600_2048|ratio 0.9 32.6; rootsift_1600_2048|adalam 44.1; rootsift_1600_2048|adalam mutual 44.5

## adalam_scannet.json: 1500 pairs, 3 match orders

| features | ratio test: AUC@5 / 10 / 20 | AdaLAM: AUC@5 / 10 / 20 | gain at 5 [95%] | matches |
|---|---|---|---|---|
| dash_upright_640_2048 | 13.9 / 27.7 / 41.6 | 14.7 / 28.6 / 42.6 | +0.7 [-0.1, +1.5] | 72 to 99 |
| aliked_640_2048 | 12.0 / 24.0 / 37.3 | 8.3 / 17.8 / 29.2 | -3.7 [-4.4, -2.9] | 44 to 36 |
| dash3d_640_2048 | 13.6 / 27.0 / 40.9 | 13.8 / 27.7 / 41.9 | +0.2 [-0.5, +1.0] | 74 to 115 |
| rootsift_640_2048 | 11.1 / 22.6 / 36.1 | 10.3 / 20.7 / 32.6 | -0.8 [-1.5, -0.0] | 44 to 32 |
| aliked_low_640_2048 | 11.6 / 23.8 / 37.3 | 9.9 / 21.0 / 33.7 | -1.7 [-2.4, -1.0] | 92 to 124 |

DASH with AdaLAM against ALIKED's best score under any setting here (picked on these pairs, which favours ALIKED), AUC@5:

- dash_upright_640_2048 minus aliked_640_2048, ratio 0.9: +2.7 [+1.7, +3.6]
- dash3d_640_2048 minus aliked_640_2048, ratio 0.9: +1.8 [+0.8, +2.9]

All variants, AUC@5: dash_upright_640_2048|ratio 0.8 13.9; dash_upright_640_2048|ratio 0.9 14.1; dash_upright_640_2048|adalam 14.8; dash_upright_640_2048|adalam mutual 14.7; aliked_640_2048|ratio 0.8 9.6; aliked_640_2048|ratio 0.9 12.0; aliked_640_2048|adalam 7.9; aliked_640_2048|adalam mutual 8.3; dash3d_640_2048|ratio 0.8 13.6; dash3d_640_2048|ratio 0.9 13.8; dash3d_640_2048|adalam 12.9; dash3d_640_2048|adalam mutual 13.8; rootsift_640_2048|ratio 0.8 11.1; rootsift_640_2048|ratio 0.9 9.0; rootsift_640_2048|adalam 10.2; rootsift_640_2048|adalam mutual 10.3; aliked_640_2048|adalam mutual fallback 0.9 8.6; dash_upright_640_2048|adalam mutual fallback 0.9 14.8; aliked_low_640_2048|ratio 0.8 9.1; aliked_low_640_2048|ratio 0.9 11.6; aliked_low_640_2048|adalam mutual 9.9

