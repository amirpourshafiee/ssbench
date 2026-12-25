## megadepth1500, 1500 pairs, long side 1600, 8192 keypoints, poselib 2.5 px, mean over 3 match orders

| | AUC@5 / 10 / 20 | difference at 5 [95%] | matches | median time per pair, 1 thread |
|---|---|---|---|---|
| DASH + AdaLAM | 65.5 / 78.6 / 87.5 |  | 1270 | 380 ms |
| twice the keypoints | 65.5 / 78.5 / 87.3 | -0.0 [-0.6, +0.6] | 1948 | 726 ms |
| viewpoint correction | 66.0 / 78.9 / 87.5 | +0.5 [+0.1, +1.0] | 1502 | 802 ms |

Viewpoint correction minus twice the keypoints: +0.5 [-0.1, +1.2]

Scene 0015 (600 pairs), viewpoint correction minus plain: +0.6 [-0.2, +1.3]
Scene 0022 (900 pairs), viewpoint correction minus plain: +0.5 [-0.1, +1.1]

## megadepth1500, 1500 pairs, long side 1600, 8192 keypoints, magsac 0.25 px, mean over 3 match orders

| | AUC@5 / 10 / 20 | difference at 5 [95%] | matches | median time per pair, 1 thread |
|---|---|---|---|---|
| DASH + AdaLAM | 61.0 / 75.3 / 85.0 |  | 1270 | 380 ms |
| twice the keypoints | 61.0 / 75.2 / 85.0 | +0.0 [-0.7, +0.8] | 1948 | 726 ms |
| viewpoint correction | 60.3 / 74.9 / 84.9 | -0.6 [-1.2, +0.0] | 1502 | 802 ms |

Viewpoint correction minus twice the keypoints: -0.7 [-1.4, +0.1]

Scene 0015 (600 pairs), viewpoint correction minus plain: -0.2 [-1.1, +0.8]
Scene 0022 (900 pairs), viewpoint correction minus plain: -1.0 [-1.8, -0.1]

Extra passes per pair: mean 1.8; none for 15% of pairs.

## scannet1500, 1500 pairs, long side 1296, 4096 keypoints, poselib10k 4.5 px, mean over 3 match orders

| | AUC@5 / 10 / 20 | difference at 5 [95%] | matches | median time per pair, 1 thread |
|---|---|---|---|---|
| DASH + AdaLAM | 16.2 / 30.5 / 44.3 |  | 228 | 182 ms |
| twice the keypoints | 16.5 / 30.8 / 44.8 | +0.3 [-0.4, +1.0] | 306 | 302 ms |
| viewpoint correction | 17.5 / 32.5 / 47.2 | +1.3 [+0.6, +1.9] | 311 | 470 ms |

Viewpoint correction minus twice the keypoints: +1.0 [+0.2, +1.7]

Extra passes per pair: mean 3.1; none for 5% of pairs.

