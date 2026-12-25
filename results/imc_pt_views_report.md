1800 pairs, 1600 px, poselib10k 2.5 px

| method | AUC@5 / 10 / 20 | viewpoint correction minus it, AUC@5 [95%] |
|---|---|---|
| DASH + AdaLAM | 62.6 / 75.1 / 83.6 | +3.4 [+2.7, +4.2] |
| twice the keypoints | 64.9 / 76.8 / 84.9 | +1.1 [+0.4, +1.9] |
| viewpoint correction | 66.0 / 78.2 / 86.3 |  |
| first look: dash_upright_8192, adalam | 62.5 / 75.0 / 83.5 | +3.5 [+2.8, +4.3] |
| first look: dash3d_2048, adalam | 57.3 / 70.2 / 79.3 | +8.7 [+7.5, +10.0] |
| first look: rootsift_2048, ratio0.8 | 39.8 / 52.9 / 64.6 | +26.2 [+24.6, +28.0] |
| first look: aliked_2048, ratio0.9 | 59.7 / 72.6 / 81.9 | +6.3 [+5.2, +7.5] |
| first look: xfeat_4096, mnn | 42.8 / 56.5 / 68.5 | +23.2 [+21.7, +24.8] |
| first look: xfeat_star_10000, star | 50.4 / 64.3 / 75.3 | +15.6 [+14.3, +17.1] |
| first look: xfeat_4096, lighterglue | 59.6 / 72.4 / 81.8 | +6.4 [+5.2, +7.6] |
| first look: aliked_2048, lightglue | 67.2 / 79.0 / 87.3 | -1.2 [-2.1, -0.2] |

| scene, AUC@5 | DASH + AdaLAM | twice the keypoints | viewpoint correction |
|---|---|---|---|
| british_museum | 53.2 | 57.7 | 53.0 |
| florence_cathedral_side | 74.8 | 75.1 | 76.4 |
| lincoln_memorial_statue | 76.7 | 76.5 | 78.1 |
| london_bridge | 54.5 | 61.2 | 64.0 |
| milan_cathedral | 66.1 | 66.1 | 66.3 |
| mount_rushmore | 51.1 | 52.5 | 51.2 |
| piazza_san_marco | 58.2 | 66.6 | 73.5 |
| sagrada_familia | 62.5 | 61.8 | 64.7 |
| st_pauls_cathedral | 68.2 | 68.1 | 68.7 |

Median time per pair, one thread, two pairs at a time, DASH + AdaLAM: 447 ms
Median time per pair, one thread, two pairs at a time, twice the keypoints: 926 ms
Median time per pair, one thread, two pairs at a time, viewpoint correction: 1020 ms
