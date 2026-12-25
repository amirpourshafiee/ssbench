## xfeat_md1500.json: 1500 pairs, 3 match orders

| method | best setting | AUC@5 / 10 / 20 | matches |
|---|---|---|---|
| dash_upright_1600_8192, adalam | poselib 2.5 px | 65.4 / 78.5 / 87.3 | 1105 |
| dash_upright_1200_4096, adalam | poselib 2.5 px | 63.1 / 76.7 / 86.1 | 598 |
| xfeat_1200_4096, mnn | poselib 2.5 px | 41.5 / 55.5 / 66.9 | 1466 |
| xfeat_1200_4096, adalam | 0.5 px | 36.5 / 51.7 / 64.3 | 1035 |
| xfeat_1600_8192, adalam | poselib 2.5 px | 48.3 / 60.9 / 70.4 | 1812 |
| xfeat_star_1600_10000, star | poselib 2.5 px | 53.4 / 68.3 / 79.4 | 2256 |
| xfeat_1600_4096, lighterglue | poselib 2.5 px | 59.1 / 73.0 / 82.8 | 1318 |
| aliked_1600_2048, ratio0.9 | poselib 2.5 px | 60.6 / 72.9 / 82.0 | 564 |
| aliked_1600_2048, adalam | poselib 2.5 px | 59.0 / 71.4 / 80.6 | 644 |
| rootsift_1600_2048, adalam | poselib 2.5 px | 46.3 / 60.0 / 70.5 | 118 |
| rootsift_1600_2048, ratio0.8 | poselib 1 px | 46.7 / 60.4 / 71.4 | 121 |
| dash3d_1600_2048, adalam | poselib 2.5 px | 61.1 / 75.2 / 84.8 | 299 |
| aliked_1600_2048, lightglue | poselib 2.5 px | 65.8 / 78.5 / 87.2 | 763 |
| aliked_1600_2048, ratio0.8 | 0.25 px | 54.8 / 67.9 / 77.6 | 382 |
| dash3d_1600_2048, ratio0.8 | 0.25 px | 56.2 / 70.7 / 81.4 | 211 |
| dash3d_1600_2048, ratio0.9 | 0.25 px | 53.7 / 69.3 / 80.9 | 318 |
| rootsift_1600_2048, ratio0.9 | 0.25 px | 31.3 / 45.3 / 58.4 | 271 |

- dash_upright_1600_8192, adalam minus xfeat_1200_4096, mnn: +23.9 [+22.3, +25.6] at 5, +20.5 [+18.8, +22.1] at 20
- dash_upright_1600_8192, adalam minus xfeat_1200_4096, adalam: +28.9 [+27.2, +30.5] at 5, +23.1 [+21.4, +24.7] at 20
- dash_upright_1600_8192, adalam minus xfeat_1600_8192, adalam: +17.1 [+15.5, +18.7] at 5, +16.9 [+15.2, +18.6] at 20
- dash_upright_1600_8192, adalam minus xfeat_star_1600_10000, star: +12.1 [+10.7, +13.5] at 5, +8.0 [+7.0, +9.0] at 20
- dash_upright_1600_8192, adalam minus xfeat_1600_4096, lighterglue: +6.3 [+5.1, +7.6] at 5, +4.5 [+3.7, +5.3] at 20
- dash_upright_1600_8192, adalam minus aliked_1600_2048, ratio0.9: +4.9 [+3.7, +6.1] at 5, +5.4 [+4.4, +6.3] at 20
- dash_upright_1600_8192, adalam minus aliked_1600_2048, adalam: +6.5 [+5.2, +7.6] at 5, +6.8 [+5.6, +7.8] at 20
- dash_upright_1600_8192, adalam minus rootsift_1600_2048, adalam: +19.2 [+17.4, +20.9] at 5, +16.8 [+15.2, +18.4] at 20
- dash_upright_1600_8192, adalam minus rootsift_1600_2048, ratio0.8: +18.7 [+17.1, +20.4] at 5, +16.0 [+14.4, +17.5] at 20
- dash_upright_1600_8192, adalam minus aliked_1600_2048, lightglue: -0.3 [-1.4, +0.8] at 5, +0.2 [-0.4, +0.8] at 20
- dash_upright_1600_8192, adalam minus aliked_1600_2048, ratio0.8: +10.6 [+9.4, +11.9] at 5, +9.7 [+8.5, +10.9] at 20
- dash_upright_1600_8192, adalam minus rootsift_1600_2048, ratio0.9: +34.1 [+32.5, +36.0] at 5, +28.9 [+27.3, +30.6] at 20
- dash3d_1600_2048, adalam minus aliked_1600_2048, ratio0.9: +0.5 [-0.7, +1.8] at 5
- dash3d_1600_2048, adalam minus aliked_1600_2048, adalam: +2.1 [+0.8, +3.3] at 5
- dash3d_1600_2048, adalam minus aliked_1600_2048, lightglue: -4.7 [-6.0, -3.4] at 5
- dash3d_1600_2048, adalam minus aliked_1600_2048, ratio0.8: +6.2 [+5.0, +7.5] at 5

## xfeat_scannet.json: 1500 pairs, 3 match orders

| method | best setting | AUC@5 / 10 / 20 | matches |
|---|---|---|---|
| dash_upright_640_2048, adalam | poselib10k 1.5 px | 15.7 / 29.9 / 44.0 | 99 |
| dash_upright_640_4096, adalam | 0.25 px | 14.9 / 28.8 / 42.7 | 102 |
| xfeat_640_4096, adalam | 0.25 px | 5.3 / 13.1 / 23.6 | 159 |
| xfeat_640_4096, mnn | poselib 2.5 px | 10.7 / 22.7 / 36.5 | 772 |
| xfeat_star_640_10000, star | poselib 2.5 px | 15.2 / 30.2 / 45.3 | 306 |
| xfeat_640_4096, lighterglue | 0.25 px | 15.1 / 30.4 / 45.9 | 600 |
| dash_upright_1296_4096, adalam | poselib10k 4.5 px | 16.1 / 30.7 / 44.7 | 132 |
| xfeat_1296_4096, mnn | poselib10k 4.5 px | 16.3 / 31.2 / 46.0 | 993 |
| xfeat_1296_4096, adalam | poselib10k 4.5 px | 12.8 / 25.8 / 39.1 | 302 |
| xfeat_star_1296_10000, star | poselib10k 4.5 px | 18.3 / 34.6 / 50.1 | 536 |
| xfeat_1296_4096, lighterglue | poselib10k 4.5 px | 20.0 / 36.4 / 51.8 | 696 |
| aliked_640_2048, ratio0.9 | poselib10k 2.5 px | 13.1 / 26.0 / 39.5 | 44 |
| aliked_low_640_2048, ratio0.9 | poselib10k 2.5 px | 13.6 / 26.6 / 40.3 | 92 |
| aliked_low_640_2048, mnn | poselib10k 1.5 px | 13.2 / 26.5 / 40.7 | 457 |

- dash_upright_1296_4096, adalam minus xfeat_640_4096, adalam: +10.8 [+9.6, +12.0] at 5, +21.0 [+19.3, +22.6] at 20
- dash_upright_1296_4096, adalam minus xfeat_640_4096, mnn: +5.4 [+4.2, +6.5] at 5, +8.1 [+6.5, +9.7] at 20
- dash_upright_1296_4096, adalam minus xfeat_star_640_10000, star: +0.9 [-0.2, +1.9] at 5, -0.7 [-2.2, +0.7] at 20
- dash_upright_1296_4096, adalam minus xfeat_640_4096, lighterglue: +1.0 [-0.0, +2.1] at 5, -1.2 [-2.8, +0.3] at 20
- dash_upright_1296_4096, adalam minus xfeat_1296_4096, mnn: -0.2 [-1.3, +0.9] at 5, -1.3 [-2.8, +0.2] at 20
- dash_upright_1296_4096, adalam minus xfeat_1296_4096, adalam: +3.3 [+2.3, +4.3] at 5, +5.5 [+4.1, +6.9] at 20
- dash_upright_1296_4096, adalam minus xfeat_star_1296_10000, star: -2.2 [-3.3, -1.2] at 5, -5.4 [-6.9, -4.0] at 20
- dash_upright_1296_4096, adalam minus xfeat_1296_4096, lighterglue: -3.9 [-4.9, -2.8] at 5, -7.1 [-8.7, -5.6] at 20
- dash_upright_1296_4096, adalam minus aliked_640_2048, ratio0.9: +3.0 [+1.9, +4.1] at 5, +5.1 [+3.8, +6.5] at 20
- dash_upright_1296_4096, adalam minus aliked_low_640_2048, ratio0.9: +2.5 [+1.5, +3.5] at 5, +4.3 [+2.9, +5.6] at 20
- dash_upright_1296_4096, adalam minus aliked_low_640_2048, mnn: +2.9 [+1.9, +3.9] at 5, +4.0 [+2.6, +5.4] at 20
- dash_upright_640_2048, adalam minus aliked_640_2048, ratio0.9: +2.6 [+1.5, +3.6] at 5
- dash_upright_640_2048, adalam minus aliked_low_640_2048, ratio0.9: +2.0 [+1.0, +3.0] at 5
- dash_upright_640_2048, adalam minus aliked_low_640_2048, mnn: +2.5 [+1.4, +3.4] at 5

