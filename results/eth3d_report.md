1462 pairs, 17 scenes, 3 match orders. Intervals: over pairs, then over whole scenes.

## Methods

| method | size, keypoints, matcher, threshold | AUC@5 / 10 / 20 | 'both' minus it, AUC@5 |
|---|---|---|---|
| DASH + AdaLAM | 1600 px, 8192, adalam, 0.5 px | 84.9 / 89.5 / 92.5 | +4.5 [+3.7, +5.4], [+3.6, +5.7] |
| twice the keypoints | 1600 px, 16384, adalam, 1 px | 87.3 / 91.5 / 94.1 | +2.1 [+1.5, +2.7], [+1.5, +2.7] |
| viewpoint correction | 1600 px, 8192, adalam, 1 px | 88.3 / 92.1 / 94.4 | +1.1 [+0.6, +1.6], [+0.5, +1.8] |
| both | 1600 px, 16384, adalam, 1 px | 89.4 / 92.9 / 94.9 |  |
| ALIKED + LightGlue | 1600 px, 2048, lightglue, 1 px | 86.2 / 90.6 / 93.4 | +3.2 [+2.0, +4.3], [+1.0, +6.0] |
| XFeat + LighterGlue | 1600 px, 4096, lighterglue, 1 px | 73.0 / 79.9 / 84.9 | +16.4 [+14.9, +17.9], [+13.5, +19.8] |
| ALIKED, ratio test | 1600 px, 2048, ratio0.9, 0.5 px | 75.9 / 81.4 / 85.2 | +13.5 [+12.0, +15.0], [+9.4, +19.3] |
| RootSIFT | 1600 px, 8192, ratio0.8, 1 px | 77.5 / 83.0 / 87.0 | +11.9 [+10.4, +13.4], [+8.2, +15.6] |
| DSP-SIFT | 1600 px, 8192, ratio0.8, 0.5 px | 79.8 / 85.2 / 89.0 | +9.5 [+8.1, +10.9], [+5.9, +13.2] |
| ORB | 1600 px, 8192, ratio0.9, 1.5 px | 37.7 / 46.2 / 54.1 | +51.7 [+49.8, +53.7], [+45.5, +59.0] |

By the rules: 'both' against viewpoint correction alone: a gain; against ALIKED + LightGlue: better.

## What each part contributes

| | size, keypoints, matcher, threshold | AUC@5 / 10 / 20 | change in AUC@5 |
|---|---|---|---|
| step 1: RootSIFT upright 8192, ratio test | 1600 px, 8192, ratio0.8, 1 px | 71.0 / 76.9 / 81.6 |  |
| step 2: + AdaLAM | 1600 px, 8192, adalam, 1 px | 71.0 / 76.9 / 81.6 | from the step before: -0.0 [-1.1, +1.1], [-2.0, +2.0] |
| step 3: + DASH detector | 1600 px, 8192, adalam, 0.5 px | 80.0 / 85.4 / 88.9 | from the step before: +9.0 [+7.7, +10.4], [+6.3, +12.5] |
| step 4: + DASH descriptor = DASH | 1600 px, 8192, adalam, 0.5 px | 85.3 / 89.8 / 92.8 | from the step before: +5.3 [+4.3, +6.4], [+4.0, +6.6] |
| DASH, ratio test instead of AdaLAM | 1600 px, 8192, ratio0.9, 1 px | 85.4 / 90.0 / 93.1 | from DASH: +0.1 [-0.8, +1.0], [-1.0, +1.2] |
| DASH, an orientation per keypoint | 1600 px, 8192, adalam, 1 px | 85.5 / 90.3 / 93.4 | from DASH: +0.2 [-0.9, +1.2], [-1.4, +1.7] |
| DASH, 2048 keypoints | 1600 px, 2048, adalam, 1.5 px | 65.9 / 73.2 / 78.5 | from DASH: -19.4 [-21.1, -17.7], [-24.9, -15.0] |
| twice the keypoints | 1600 px, 16384, adalam, 1 px | 87.3 / 91.5 / 94.1 | from DASH: +2.4 [+1.6, +3.1], [+1.2, +3.7] |
| viewpoint correction | 1600 px, 8192, adalam, 1 px | 88.3 / 92.1 / 94.4 | from DASH: +3.4 [+2.6, +4.2], [+2.7, +4.2] |
| both | 1600 px, 16384, adalam, 1 px | 89.4 / 92.9 / 94.9 | from DASH: +4.5 [+3.7, +5.4], [+3.6, +5.7] |

## Scenes, AUC@5

| scene | pairs | DASH + AdaLAM | viewpoint correction | both | ALIKED + LightGlue | DSP-SIFT |
|---|---|---|---|---|---|---|
| botanical_garden | 62 | 83.0 | 86.3 | 90.7 | 88.2 | 80.9 |
| boulders | 68 | 91.6 | 90.8 | 94.0 | 93.3 | 92.7 |
| bridge | 100 | 94.4 | 97.5 | 98.1 | 97.3 | 94.6 |
| courtyard | 100 | 85.5 | 91.1 | 91.4 | 73.5 | 84.0 |
| delivery_area | 100 | 88.1 | 91.6 | 93.8 | 90.7 | 86.2 |
| electro | 100 | 88.7 | 93.2 | 94.1 | 91.0 | 81.8 |
| exhibition_hall | 100 | 73.0 | 75.4 | 75.9 | 71.8 | 82.0 |
| facade | 100 | 91.9 | 94.5 | 94.6 | 93.9 | 91.4 |
| kicker | 100 | 87.9 | 91.3 | 90.7 | 90.6 | 77.6 |
| living_room | 100 | 84.8 | 87.5 | 87.6 | 85.3 | 80.3 |
| observatory | 40 | 85.3 | 91.2 | 93.5 | 90.1 | 92.7 |
| office | 75 | 60.7 | 63.6 | 63.6 | 68.4 | 39.8 |
| old_computer | 100 | 80.7 | 83.0 | 83.0 | 82.8 | 60.7 |
| playground | 100 | 81.7 | 86.1 | 90.2 | 89.5 | 81.9 |
| relief | 63 | 85.6 | 93.7 | 94.7 | 89.2 | 76.7 |
| relief_2 | 54 | 94.4 | 96.6 | 97.8 | 89.5 | 81.3 |
| terrains | 100 | 91.8 | 94.7 | 94.9 | 90.0 | 80.8 |

Median time per pair, one thread, two pairs at a time, DASH + AdaLAM: 283 ms
Median time per pair, one thread, two pairs at a time, twice the keypoints: 376 ms
Median time per pair, one thread, two pairs at a time, viewpoint correction: 713 ms
Median time per pair, one thread, two pairs at a time, both: 874 ms
