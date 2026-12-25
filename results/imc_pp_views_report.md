600 pairs, 1024 px, poselib10k 4 px

| method | AUC@5 / 10 / 20 | viewpoint correction minus it, AUC@5 [95%] |
|---|---|---|
| DASH + AdaLAM | 63.5 / 75.6 / 83.1 | +3.0 [+1.9, +4.3] |
| twice the keypoints | 65.9 / 77.1 / 84.3 | +0.7 [-0.5, +1.9] |
| viewpoint correction | 66.5 / 78.6 / 85.9 |  |
| first look: dash_upright_8192, adalam | 63.4 / 75.5 / 83.0 | +3.1 [+2.0, +4.4] |
| first look: dash3d_2048, adalam | 52.5 / 65.5 / 74.3 | +14.0 [+11.9, +16.2] |
| first look: rootsift_2048, ratio0.8 | 50.9 / 63.0 / 71.9 | +15.6 [+12.8, +18.3] |
| first look: aliked_2048, ratio0.9 | 59.2 / 71.4 / 79.4 | +7.3 [+5.5, +9.5] |
| first look: xfeat_4096, mnn | 47.9 / 59.8 / 68.9 | +18.6 [+16.0, +21.3] |
| first look: xfeat_star_10000, star | 58.3 / 71.1 / 80.0 | +8.2 [+6.2, +10.2] |
| first look: xfeat_4096, lighterglue | 62.6 / 75.9 / 84.6 | +3.9 [+2.1, +5.8] |
| first look: aliked_2048, lightglue | 69.3 / 81.2 / 88.7 | -2.8 [-4.6, -1.0] |

| scene, AUC@5 | DASH + AdaLAM | twice the keypoints | viewpoint correction |
|---|---|---|---|
| lizard | 60.9 | 63.5 | 65.7 |
| pond | 56.8 | 58.1 | 59.7 |
| tree_new | 73.3 | 76.5 | 74.6 |

Median time per pair, one thread, two pairs at a time, DASH + AdaLAM: 328 ms
Median time per pair, one thread, two pairs at a time, twice the keypoints: 506 ms
Median time per pair, one thread, two pairs at a time, viewpoint correction: 795 ms
