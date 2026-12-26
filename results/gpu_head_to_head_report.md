Median time per pair in ms, 21 pairs, 1600 px, best of 3 runs.

| | Tesla T4 | NVIDIA A10 | NVIDIA A100-SXM4-40GB |
|---|---|---|---|
| DASH (C++, 8 cores) | 78 | 67 | 97 |
| DASH, viewpoint correction, 16384 (C++, 8 cores) | 251 | 200 | 319 |
| DASH | 34 | 17 | 17 |
| DASH, viewpoint correction, 16384 | 142 | 81 | 87 |
| DASH, everything on, 16384 | 354 | 233 | 199 |
| ALIKED 2048 + LightGlue | 214 | 97 | 51 |
| ALIKED 2048 + LightGlue, fast | 183 | 90 | 55 |
| ALIKED 4096 + LightGlue | 358 | 148 | 70 |
| ALIKED 4096 + LightGlue, fast | 266 | 117 | 64 |
| ALIKED 8192 + LightGlue | 591 | 224 | 103 |
| ALIKED 8192 + LightGlue, fast | 334 | 134 | 67 |
| ALIKED 2048 + LightGlue, authors' code | 202 | 97 | 55 |
| ALIKED 2048 + LightGlue, authors' code, fast | 170 | 88 | 58 |
| ALIKED 4096 + LightGlue, authors' code, fast | 201 | 97 | 62 |
| XFeat 4096 + LighterGlue | 71 | 39 | 52 |
| XFeat 4096, nearest neighbours | 43 | 26 | 36 |

Of which ALIKED itself: Tesla T4 2048 159, 2048 fast 159, 4096 222, 4096 fast 221, 8192 222, 8192 fast 222; NVIDIA A10 2048 72, 2048 fast 73, 4096 95, 4096 fast 95, 8192 95, 8192 fast 95; NVIDIA A100-SXM4-40GB 2048 34, 2048 fast 34, 4096 41, 4096 fast 41, 8192 41, 8192 fast 41

Accuracy on NVIDIA A10, 1462 pairs, 17 scenes, 3 match orders. Differences: over pairs, then over whole scenes.

| | AUC@5 / 10 / 20 | 'DASH, viewpoint correction, 16384' minus it, AUC@5 | verdict |
|---|---|---|---|
| DASH | 85.1 / 89.6 / 92.5 | +4.4 [+3.6, +5.3], [+3.4, +5.7] | better |
| DASH, viewpoint correction, 16384 | 89.5 / 92.9 / 95.0 |  |  |
| DASH, everything on, 16384 | 91.6 / 94.5 / 96.4 | -2.1 [-2.8, -1.3], [-3.5, -0.9] | level and worse |
| ALIKED 2048 + LightGlue | 86.2 / 90.5 / 93.4 | +3.3 [+2.2, +4.5], [+1.3, +6.2] | better |
| ALIKED 2048 + LightGlue, fast | 86.2 / 90.6 / 93.5 | +3.3 [+2.2, +4.4], [+0.9, +6.5] | better |
| ALIKED 4096 + LightGlue | 88.4 / 92.3 / 94.6 | +1.1 [-0.1, +2.2], [-1.6, +4.1] | level |
| ALIKED 4096 + LightGlue, fast | 88.5 / 92.3 / 94.7 | +1.0 [-0.1, +2.1], [-1.9, +4.4] | level |
| ALIKED 8192 + LightGlue | 89.3 / 92.7 / 94.9 | +0.2 [-0.9, +1.1], [-1.9, +2.5] | level |
| ALIKED 8192 + LightGlue, fast | 89.4 / 92.9 / 95.1 | +0.1 [-1.0, +1.1], [-2.3, +3.0] | level |
| XFeat 4096 + LighterGlue | 73.2 / 80.1 / 84.9 | +16.3 [+14.8, +17.7], [+13.3, +19.8] | better |
| XFeat 4096, nearest neighbours | 49.0 / 57.1 / 64.5 | +40.5 [+38.7, +42.5], [+33.9, +48.5] | better |
