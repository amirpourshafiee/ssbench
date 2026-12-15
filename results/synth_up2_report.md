Homography accuracy: share of pairs with mean corner error <= 5 px, magsac at 3 px threshold.

| config | overall [95% CI] | scale | rotation | viewpoint | illumination | precision | matches |
|---|---|---|---|---|---|---|---|
| rootsift+ratio0.8 | 97 [92-100] | 100 | 100 | 93 | 93 | 88% | 391 |
| rootsift+ratio0.9 | 95 [90-100] | 93 | 100 | 93 | 93 | 74% | 471 |
| rootsift+lightglue | 95 [88-100] | 87 | 100 | 100 | 93 | 96% | 528 |
| aliked+lightglue | 80 [70-90] | 67 | 60 | 100 | 93 | 86% | 396 |
| disk+lightglue | 72 [60-83] | 60 | 33 | 100 | 93 | 79% | 689 |
| aliked+ratio0.9 | 67 [55-78] | 53 | 13 | 100 | 100 | 67% | 254 |
| disk+ratio0.9 | 60 [48-73] | 40 | 7 | 100 | 93 | 64% | 359 |
| aliked+ratio0.8 | 58 [47-70] | 40 | 7 | 93 | 93 | 77% | 192 |
| disk+ratio0.8 | 45 [33-57] | 7 | 0 | 93 | 80 | 94% | 228 |

Detector repeatability at 3 px (mutual nearest neighbours among co-visible keypoints), mean over pairs, and extraction time per image:

| extractor | scale | rotation | viewpoint | illumination | s/img |
|---|---|---|---|---|---|
| rootsift | 65% | 58% | 54% | 46% | 0.10 |
| disk | 69% | 65% | 75% | 45% | 2.77 |
| aliked | 74% | 53% | 83% | 75% | 1.00 |

Homography accuracy: share of pairs with mean corner error <= 2 px, magsac at 3 px threshold.

| config | overall [95% CI] | scale | rotation | viewpoint | illumination | precision | matches |
|---|---|---|---|---|---|---|---|
| rootsift+ratio0.9 | 92 [85-97] | 80 | 100 | 93 | 93 | 74% | 471 |
| rootsift+ratio0.8 | 92 [83-98] | 87 | 100 | 93 | 87 | 88% | 391 |
| rootsift+lightglue | 90 [82-97] | 87 | 100 | 93 | 80 | 96% | 528 |
| aliked+lightglue | 77 [67-87] | 67 | 60 | 93 | 87 | 86% | 396 |
| disk+lightglue | 67 [55-78] | 53 | 27 | 93 | 93 | 79% | 689 |
| disk+ratio0.9 | 57 [43-70] | 27 | 7 | 100 | 93 | 64% | 359 |
| aliked+ratio0.9 | 55 [43-67] | 33 | 7 | 93 | 87 | 67% | 254 |
| aliked+ratio0.8 | 50 [37-63] | 27 | 0 | 93 | 80 | 77% | 192 |
| disk+ratio0.8 | 45 [33-57] | 7 | 0 | 93 | 80 | 94% | 228 |

Detector repeatability at 3 px (mutual nearest neighbours among co-visible keypoints), mean over pairs, and extraction time per image:

| extractor | scale | rotation | viewpoint | illumination | s/img |
|---|---|---|---|---|---|
| rootsift | 65% | 58% | 54% | 46% | 0.10 |
| disk | 69% | 65% | 75% | 45% | 2.77 |
| aliked | 74% | 53% | 83% | 75% | 1.00 |

Homography accuracy: share of pairs with mean corner error <= 5 px, ransac at 3 px threshold.

| config | overall [95% CI] | scale | rotation | viewpoint | illumination | precision | matches |
|---|---|---|---|---|---|---|---|
| rootsift+ratio0.9 | 98 [95-100] | 100 | 100 | 93 | 100 | 74% | 471 |
| rootsift+ratio0.8 | 97 [92-100] | 100 | 100 | 93 | 93 | 88% | 391 |
| rootsift+lightglue | 92 [83-98] | 87 | 100 | 93 | 87 | 96% | 528 |
| aliked+lightglue | 75 [65-87] | 67 | 47 | 100 | 87 | 86% | 396 |
| disk+lightglue | 70 [58-82] | 53 | 33 | 100 | 93 | 79% | 689 |
| aliked+ratio0.9 | 67 [55-78] | 53 | 13 | 100 | 100 | 67% | 254 |
| aliked+ratio0.8 | 62 [50-73] | 47 | 13 | 93 | 93 | 77% | 192 |
| disk+ratio0.9 | 60 [48-73] | 40 | 7 | 100 | 93 | 64% | 359 |
| disk+ratio0.8 | 43 [32-55] | 7 | 0 | 93 | 73 | 94% | 228 |

Detector repeatability at 3 px (mutual nearest neighbours among co-visible keypoints), mean over pairs, and extraction time per image:

| extractor | scale | rotation | viewpoint | illumination | s/img |
|---|---|---|---|---|---|
| rootsift | 65% | 58% | 54% | 46% | 0.10 |
| disk | 69% | 65% | 75% | 45% | 2.77 |
| aliked | 74% | 53% | 83% | 75% | 1.00 |

