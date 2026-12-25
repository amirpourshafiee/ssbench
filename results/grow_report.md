## test_pt: 1800 pairs, long side 1600, 8192 keypoints (twice as many where it says so), mean over 3 match orders

| | AUC@5 / 10 / 20 | minus plain, AUC@5 [95%] | minus twice the keypoints | pose estimator, px | matches | median time per pair, 1 thread |
|---|---|---|---|---|---|---|
| DASH + AdaLAM | 62.6 / 75.1 / 83.6 |  | -2.3 [-3.0, -1.6] | poselib10k 2.5 | 1135 | 447 ms (stored) |
| twice the keypoints | 64.9 / 76.8 / 84.9 | +2.3 [+1.6, +3.0] |  | poselib10k 2.5 | 1969 | 926 ms (stored) |
| viewpoint correction | 66.0 / 78.2 / 86.3 | +3.4 [+2.7, +4.2] | +1.1 [+0.4, +1.9] | poselib10k 2.5 | 1392 | 1020 ms (stored) |
| growing | 64.4 / 76.9 / 85.2 | +1.8 [+1.2, +2.4] | -0.5 [-1.3, +0.3] | poselib10k 2.5 | 2464 | 559 ms |
| twice, saddles | 65.1 / 77.1 / 85.2 | +2.5 [+1.9, +3.3] | +0.3 [+0.0, +0.5] | poselib10k 2.5 | 2035 | 760 ms |
| twice, saddles, growing | 66.4 / 78.5 / 86.5 | +3.9 [+3.1, +4.6] | +1.6 [+1.0, +2.2] | poselib10k 2.5 | 3325 | 933 ms |
| twice, saddles, growing, viewpoint correction | 68.7 / 80.3 / 88.0 | +6.1 [+5.1, +7.1] | +3.8 [+3.1, +4.7] | poselib10k 2.5 | 3827 | 1885 ms |
| both | 67.6 / 79.4 / 87.1 | +5.1 [+4.2, +6.0] | +2.8 [+2.2, +3.4] | poselib10k 2.5 | 2423 | 1476 ms |
| ALIKED + LightGlue | 67.2 / 79.0 / 87.3 | +4.6 [+3.4, +5.9] | +2.3 [+1.3, +3.5] | as stored | 655 | |
| XFeat + LighterGlue | 59.6 / 72.4 / 81.8 | -3.0 [-4.1, -1.7] | -5.2 [-6.4, -4.0] | as stored | 1063 | |

- Twice, saddles, growing minus ALIKED + LightGlue: -0.8 [-1.8, +0.3].
- Twice, saddles, growing, viewpoint correction minus ALIKED + LightGlue: +1.5 [+0.7, +2.4].
- Twice, saddles, growing minus XFeat + LighterGlue: +6.8 [+5.5, +7.9].
- Twice, saddles, growing, viewpoint correction minus XFeat + LighterGlue: +9.1 [+7.9, +10.2].
- Twice, saddles, growing, viewpoint correction minus viewpoint correction alone (half the keypoints): +2.7 [+1.9, +3.4].
- Twice, saddles, growing, viewpoint correction minus the same without saddles and growing (both): +1.0 [+0.5, +1.6].
- Both minus ALIKED + LightGlue: +0.4 [-0.5, +1.4].
- Both minus XFeat + LighterGlue: +8.0 [+6.8, +9.2].
- Growing on top of twice the keypoints and saddles: +1.3 [+0.7, +1.9].
- Twice, saddles, growing with whole scenes resampled: minus plain +3.9 [+1.5, +6.6], minus twice the keypoints +1.6 [+0.8, +2.4], minus ALIKED + LightGlue -0.8 [-3.7, +2.6], minus XFeat + LighterGlue +6.8 [+2.6, +11.2].
- Twice, saddles, growing, viewpoint correction with whole scenes resampled: minus plain +6.1 [+2.8, +10.1], minus twice the keypoints +3.8 [+2.2, +5.7], minus ALIKED + LightGlue +1.5 [-0.8, +4.1], minus XFeat + LighterGlue +9.1 [+4.5, +13.9], minus both +1.0 [+0.5, +1.6].
- Both with whole scenes resampled: minus plain +5.1 [+1.8, +9.1], minus twice the keypoints +2.8 [+1.0, +4.9], minus ALIKED + LightGlue +0.4 [-1.6, +2.7], minus XFeat + LighterGlue +8.0 [+3.7, +12.7].

| scene, AUC@5 | DASH + AdaLAM | twice the keypoints | viewpoint correction | growing | twice, saddles | twice, saddles, growing | twice, saddles, growing, viewpoint correction | both |
|---|---|---|---|---|---|---|---|---|
| british_museum (200) | 53.2 | 57.7 | 53.0 | 55.7 | 57.8 | 58.2 | 60.0 | 58.4 |
| florence_cathedral_side (200) | 74.8 | 75.1 | 76.4 | 76.6 | 75.1 | 76.2 | 76.5 | 75.9 |
| lincoln_memorial_statue (200) | 76.7 | 76.5 | 78.1 | 77.7 | 78.8 | 79.2 | 81.1 | 78.8 |
| london_bridge (200) | 54.5 | 61.2 | 64.0 | 57.1 | 61.3 | 63.0 | 67.6 | 67.2 |
| milan_cathedral (200) | 66.1 | 66.1 | 66.3 | 65.7 | 66.1 | 66.4 | 66.6 | 66.6 |
| mount_rushmore (200) | 51.1 | 52.5 | 51.2 | 54.5 | 52.5 | 54.7 | 55.0 | 52.6 |
| piazza_san_marco (200) | 58.2 | 66.6 | 73.5 | 63.5 | 66.6 | 70.9 | 77.4 | 76.8 |
| sagrada_familia (200) | 62.5 | 61.8 | 64.7 | 62.7 | 61.8 | 62.8 | 65.6 | 64.7 |
| st_pauls_cathedral (200) | 68.2 | 68.1 | 68.7 | 67.9 | 68.1 | 68.4 | 70.2 | 69.8 |

## test_pp: 600 pairs, long side 1024, 8192 keypoints (twice as many where it says so), mean over 3 match orders

| | AUC@5 / 10 / 20 | minus plain, AUC@5 [95%] | minus twice the keypoints | pose estimator, px | matches | median time per pair, 1 thread |
|---|---|---|---|---|---|---|
| DASH + AdaLAM | 63.5 / 75.6 / 83.1 |  | -2.4 [-3.4, -1.4] | poselib10k 4 | 1078 | 328 ms (stored) |
| twice the keypoints | 65.9 / 77.1 / 84.3 | +2.4 [+1.4, +3.4] |  | poselib10k 4 | 1456 | 506 ms (stored) |
| viewpoint correction | 66.5 / 78.6 / 85.9 | +3.0 [+1.9, +4.3] | +0.7 [-0.5, +1.9] | poselib10k 4 | 1378 | 795 ms (stored) |
| growing | 65.1 / 77.0 / 84.4 | +1.6 [+0.8, +2.6] | -0.7 [-1.7, +0.3] | poselib10k 4 | 1880 | 367 ms |
| twice, saddles | 65.6 / 77.2 / 84.3 | +2.1 [+1.2, +3.2] | -0.2 [-0.7, +0.3] | poselib10k 4 | 2033 | 562 ms |
| twice, saddles, growing | 66.3 / 77.8 / 84.9 | +2.8 [+1.9, +3.9] | +0.4 [-0.2, +1.1] | poselib10k 4 | 2848 | 669 ms |
| twice, saddles, growing, viewpoint correction | 68.5 / 80.0 / 86.9 | +5.0 [+3.7, +6.5] | +2.6 [+1.5, +4.0] | poselib10k 4 | 3414 | 1460 ms |
| both | 68.5 / 79.7 / 86.7 | +5.0 [+3.7, +6.5] | +2.6 [+1.6, +3.8] | poselib10k 4 | 1816 | 788 ms |
| ALIKED + LightGlue | 69.3 / 81.2 / 88.7 | +5.8 [+3.7, +7.9] | +3.5 [+1.4, +5.4] | as stored | 415 | |
| XFeat + LighterGlue | 62.6 / 75.9 / 84.6 | -0.9 [-2.9, +1.1] | -3.2 [-5.3, -1.2] | as stored | 769 | |

- Twice, saddles, growing minus ALIKED + LightGlue: -3.0 [-4.9, -1.1].
- Twice, saddles, growing, viewpoint correction minus ALIKED + LightGlue: -0.9 [-2.6, +1.0].
- Twice, saddles, growing minus XFeat + LighterGlue: +3.6 [+1.6, +5.7].
- Twice, saddles, growing, viewpoint correction minus XFeat + LighterGlue: +5.8 [+4.1, +7.7].
- Twice, saddles, growing, viewpoint correction minus viewpoint correction alone (half the keypoints): +2.0 [+1.1, +2.9].
- Twice, saddles, growing, viewpoint correction minus the same without saddles and growing (both): -0.0 [-0.7, +0.8].
- Both minus ALIKED + LightGlue: -0.9 [-2.5, +0.9].
- Both minus XFeat + LighterGlue: +5.8 [+3.9, +7.8].
- Growing on top of twice the keypoints and saddles: +0.6 [-0.1, +1.3].
- Twice, saddles, growing with whole scenes resampled: minus plain +2.8 [+0.9, +4.3], minus twice the keypoints +0.4 [-0.4, +1.7], minus ALIKED + LightGlue -3.0 [-6.3, +1.2], minus XFeat + LighterGlue +3.6 [-2.7, +10.8].
- Twice, saddles, growing, viewpoint correction with whole scenes resampled: minus plain +5.0 [+3.8, +6.8], minus twice the keypoints +2.6 [+0.6, +4.3], minus ALIKED + LightGlue -0.9 [-2.9, +1.9], minus XFeat + LighterGlue +5.8 [+0.7, +11.4], minus both -0.0 [-0.2, +0.3].
- Both with whole scenes resampled: minus plain +5.0 [+3.9, +7.0], minus twice the keypoints +2.6 [+0.8, +4.4], minus ALIKED + LightGlue -0.9 [-3.3, +2.0], minus XFeat + LighterGlue +5.8 [+0.4, +11.6].

| scene, AUC@5 | DASH + AdaLAM | twice the keypoints | viewpoint correction | growing | twice, saddles | twice, saddles, growing | twice, saddles, growing, viewpoint correction | both |
|---|---|---|---|---|---|---|---|---|
| lizard (200) | 60.9 | 63.5 | 65.7 | 64.4 | 63.5 | 65.2 | 67.7 | 67.9 |
| pond (200) | 56.8 | 58.1 | 59.7 | 57.1 | 58.0 | 57.7 | 61.0 | 60.7 |
| tree_new (200) | 73.3 | 76.5 | 74.6 | 74.3 | 75.8 | 76.5 | 77.1 | 77.2 |

## megadepth1500: 1500 pairs, long side 1600, 8192 keypoints (twice as many where it says so), mean over 3 match orders

| | AUC@5 / 10 / 20 | minus plain, AUC@5 [95%] | minus twice the keypoints | pose estimator, px | matches | median time per pair, 1 thread |
|---|---|---|---|---|---|---|
| DASH + AdaLAM | 65.5 / 78.6 / 87.5 |  | +0.0 [-0.6, +0.6] | poselib 2.5 | 1270 | 380 ms (stored) |
| twice the keypoints | 65.5 / 78.5 / 87.3 | -0.0 [-0.6, +0.6] |  | poselib 2.5 | 1948 | 726 ms (stored) |
| viewpoint correction | 66.0 / 78.9 / 87.5 | +0.5 [+0.1, +1.0] | +0.5 [-0.1, +1.2] | poselib 2.5 | 1502 | 802 ms (stored) |
| growing | 66.1 / 78.9 / 87.7 | +0.6 [-0.1, +1.4] | +0.6 [-0.1, +1.4] | poselib 2.5 | 2698 | 604 ms |
| twice, saddles | 65.3 / 78.4 / 87.2 | -0.2 [-0.7, +0.5] | -0.2 [-0.4, +0.2] | poselib 2.5 | 2211 | 770 ms |
| twice, saddles, growing | 66.1 / 78.9 / 87.5 | +0.7 [-0.1, +1.5] | +0.7 [+0.1, +1.3] | poselib 2.5 | 3655 | 984 ms |
| twice, saddles, growing, viewpoint correction | 66.6 / 79.3 / 87.8 | +1.1 [+0.4, +2.0] | +1.1 [+0.5, +1.9] | poselib 2.5 | 4096 | 1830 ms |
| both | 66.0 / 78.9 / 87.5 | +0.5 [-0.1, +1.2] | +0.5 [+0.1, +1.0] | poselib 2.5 | 2296 | 1118 ms |
| ALIKED + LightGlue | 65.8 / 78.5 / 87.2 | +0.3 [-0.8, +1.4] | +0.3 [-0.8, +1.4] | as stored | 748 | |
| XFeat + LighterGlue | 59.1 / 73.0 / 82.8 | -6.3 [-7.6, -5.0] | -6.3 [-7.6, -5.1] | as stored | 1301 | |

- Twice, saddles, growing minus ALIKED + LightGlue: +0.4 [-0.6, +1.4].
- Twice, saddles, growing, viewpoint correction minus ALIKED + LightGlue: +0.8 [-0.1, +1.8].
- Twice, saddles, growing minus XFeat + LighterGlue: +7.0 [+5.7, +8.3].
- Twice, saddles, growing, viewpoint correction minus XFeat + LighterGlue: +7.5 [+6.1, +8.7].
- Twice, saddles, growing, viewpoint correction minus viewpoint correction alone (half the keypoints): +0.6 [-0.1, +1.3].
- Twice, saddles, growing, viewpoint correction minus the same without saddles and growing (both): +0.6 [+0.1, +1.2].
- Both minus ALIKED + LightGlue: +0.2 [-0.8, +1.2].
- Both minus XFeat + LighterGlue: +6.8 [+5.6, +8.1].
- Growing on top of twice the keypoints and saddles: +0.8 [+0.2, +1.5].

| scene, AUC@5 | DASH + AdaLAM | twice the keypoints | viewpoint correction | growing | twice, saddles | twice, saddles, growing | twice, saddles, growing, viewpoint correction | both |
|---|---|---|---|---|---|---|---|---|
| 0015 (600) | 73.3 | 73.4 | 73.9 | 74.6 | 73.4 | 74.5 | 74.8 | 74.1 |
| 0022 (900) | 60.3 | 60.2 | 60.8 | 60.4 | 59.9 | 60.6 | 61.2 | 60.6 |

## megadepth1500: 1500 pairs, long side 1600, 8192 keypoints (twice as many where it says so), mean over 3 match orders

| | AUC@5 / 10 / 20 | minus plain, AUC@5 [95%] | minus twice the keypoints | pose estimator, px | matches | median time per pair, 1 thread |
|---|---|---|---|---|---|---|
| DASH + AdaLAM | 61.0 / 75.3 / 85.0 |  | -0.0 [-0.8, +0.7] | magsac 0.25 | 1270 | 380 ms (stored) |
| twice the keypoints | 61.0 / 75.2 / 85.0 | +0.0 [-0.7, +0.8] |  | magsac 0.25 | 1948 | 726 ms (stored) |
| viewpoint correction | 60.3 / 74.9 / 84.9 | -0.6 [-1.2, -0.0] | -0.7 [-1.5, +0.1] | magsac 0.25 | 1502 | 802 ms (stored) |
| growing | 59.8 / 74.5 / 84.8 | -1.2 [-2.1, -0.3] | -1.2 [-2.1, -0.5] | magsac 0.25 | 2698 | 604 ms |
| twice, saddles | 60.9 / 75.2 / 85.0 | -0.1 [-0.9, +0.7] | -0.1 [-0.5, +0.3] | magsac 0.25 | 2211 | 770 ms |
| twice, saddles, growing | 59.8 / 74.5 / 84.7 | -1.2 [-2.0, -0.3] | -1.2 [-2.0, -0.4] | magsac 0.25 | 3655 | 984 ms |
| twice, saddles, growing, viewpoint correction | 60.3 / 74.7 / 84.8 | -0.6 [-1.6, +0.2] | -0.7 [-1.5, +0.2] | magsac 0.25 | 4096 | 1830 ms |
| both | 60.3 / 74.7 / 84.8 | -0.7 [-1.5, +0.2] | -0.7 [-1.4, +0.0] | magsac 0.25 | 2296 | 1118 ms |
| ALIKED + LightGlue | 63.1 / 76.2 / 85.5 | +2.1 [+1.2, +3.1] | +2.1 [+1.1, +3.1] | as stored | 748 | |
| XFeat + LighterGlue | 54.5 / 69.5 / 80.3 | -6.5 [-7.7, -5.2] | -6.5 [-7.8, -5.4] | as stored | 1301 | |

- Twice, saddles, growing minus ALIKED + LightGlue: -3.3 [-4.2, -2.3].
- Twice, saddles, growing, viewpoint correction minus ALIKED + LightGlue: -2.8 [-3.7, -1.8].
- Twice, saddles, growing minus XFeat + LighterGlue: +5.3 [+4.1, +6.5].
- Twice, saddles, growing, viewpoint correction minus XFeat + LighterGlue: +5.8 [+4.6, +7.0].
- Twice, saddles, growing, viewpoint correction minus viewpoint correction alone (half the keypoints): -0.0 [-0.8, +0.9].
- Twice, saddles, growing, viewpoint correction minus the same without saddles and growing (both): +0.0 [-0.8, +0.9].
- Both minus ALIKED + LightGlue: -2.8 [-3.7, -1.7].
- Both minus XFeat + LighterGlue: +5.8 [+4.6, +7.0].
- Growing on top of twice the keypoints and saddles: -1.1 [-1.9, -0.3].

| scene, AUC@5 | DASH + AdaLAM | twice the keypoints | viewpoint correction | growing | twice, saddles | twice, saddles, growing | twice, saddles, growing, viewpoint correction | both |
|---|---|---|---|---|---|---|---|---|
| 0015 (600) | 69.1 | 69.7 | 68.9 | 70.4 | 69.8 | 69.7 | 70.1 | 69.7 |
| 0022 (900) | 55.6 | 55.3 | 54.7 | 52.7 | 55.0 | 53.3 | 53.8 | 54.2 |

## scannet1500: 1500 pairs, long side 1296, 4096 keypoints (twice as many where it says so), mean over 3 match orders

| | AUC@5 / 10 / 20 | minus plain, AUC@5 [95%] | minus twice the keypoints | pose estimator, px | matches | median time per pair, 1 thread |
|---|---|---|---|---|---|---|
| DASH + AdaLAM | 16.2 / 30.5 / 44.3 |  | -0.3 [-1.0, +0.4] | poselib10k 4.5 | 228 | 182 ms (stored) |
| twice the keypoints | 16.5 / 30.8 / 44.8 | +0.3 [-0.4, +1.0] |  | poselib10k 4.5 | 306 | 302 ms (stored) |
| viewpoint correction | 17.5 / 32.5 / 47.2 | +1.3 [+0.7, +1.9] | +1.0 [+0.2, +1.7] | poselib10k 4.5 | 311 | 470 ms (stored) |
| growing | 16.8 / 31.3 / 45.4 | +0.6 [-0.1, +1.4] | +0.3 [-0.5, +1.1] | poselib10k 4.5 | 939 | 244 ms |
| twice, saddles | 17.1 / 31.7 / 45.8 | +0.9 [+0.2, +1.6] | +0.6 [+0.1, +1.0] | poselib10k 4.5 | 355 | 308 ms |
| twice, saddles, growing | 17.7 / 32.9 / 47.1 | +1.5 [+0.7, +2.4] | +1.2 [+0.5, +2.0] | poselib10k 4.5 | 1021 | 366 ms |
| twice, saddles, growing, viewpoint correction | 19.1 / 35.4 / 49.7 | +2.9 [+2.0, +3.9] | +2.6 [+1.7, +3.5] | poselib10k 4.5 | 1200 | 852 ms |
| both | 17.5 / 32.7 / 47.4 | +1.4 [+0.6, +2.0] | +1.0 [+0.5, +1.6] | poselib10k 4.5 | 423 | 611 ms |
| XFeat + LighterGlue | 20.0 / 36.4 / 51.8 | +3.8 [+2.7, +4.9] | +3.4 [+2.3, +4.6] | as stored | 710 | |

- Twice, saddles, growing minus XFeat + LighterGlue: -2.2 [-3.3, -1.1].
- Twice, saddles, growing, viewpoint correction minus XFeat + LighterGlue: -0.8 [-1.9, +0.2].
- Twice, saddles, growing, viewpoint correction minus viewpoint correction alone (half the keypoints): +1.7 [+0.9, +2.5].
- Twice, saddles, growing, viewpoint correction minus the same without saddles and growing (both): +1.6 [+0.9, +2.3].
- Both minus XFeat + LighterGlue: -2.4 [-3.5, -1.3].
- Growing on top of twice the keypoints and saddles: +0.6 [-0.0, +1.4].
- Twice, saddles, growing with whole scenes resampled: minus plain +1.5 [+0.6, +2.5], minus twice the keypoints +1.2 [+0.4, +2.1], minus XFeat + LighterGlue -2.2 [-3.4, -1.1].
- Twice, saddles, growing, viewpoint correction with whole scenes resampled: minus plain +2.9 [+2.0, +4.0], minus twice the keypoints +2.6 [+1.8, +3.4], minus XFeat + LighterGlue -0.8 [-2.1, +0.4], minus both +1.6 [+0.9, +2.4].
- Both with whole scenes resampled: minus plain +1.4 [+0.6, +2.2], minus twice the keypoints +1.0 [+0.5, +1.6], minus XFeat + LighterGlue -2.4 [-3.4, -1.4].

