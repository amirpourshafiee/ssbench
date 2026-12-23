Homography accuracy: share of pairs with mean corner error <= 5 px, magsac at 3 px threshold.

| config | overall [95% CI] | scale | rotation | viewpoint | illumination | precision | matches |
|---|---|---|---|---|---|---|---|
| dash+ratio0.9 | 95 [91-98] | 83 | 100 | 100 | 97 | 89% | 552 |
| dash+ratio0.8 | 94 [90-98] | 80 | 100 | 100 | 97 | 96% | 495 |
| sift+ratio0.8 | 93 [88-98] | 80 | 100 | 100 | 93 | 88% | 259 |
| sift+ratio0.9 | 92 [88-97] | 73 | 100 | 100 | 97 | 77% | 298 |

Detector repeatability at 3 px (mutual nearest neighbours among co-visible keypoints), mean over pairs, and extraction time per image:

| extractor | scale | rotation | viewpoint | illumination | s/img |
|---|---|---|---|---|---|
| sift | 63% | 60% | 51% | 38% | 0.03 |
| dash | 71% | 65% | 58% | 42% | 0.01 |

Homography accuracy: share of pairs with mean corner error <= 2 px, magsac at 3 px threshold.

| config | overall [95% CI] | scale | rotation | viewpoint | illumination | precision | matches |
|---|---|---|---|---|---|---|---|
| dash+ratio0.9 | 91 [86-96] | 67 | 100 | 100 | 97 | 89% | 552 |
| dash+ratio0.8 | 89 [83-95] | 60 | 100 | 100 | 97 | 96% | 495 |
| sift+ratio0.9 | 88 [82-92] | 63 | 100 | 97 | 90 | 77% | 298 |
| sift+ratio0.8 | 87 [81-92] | 67 | 100 | 97 | 83 | 88% | 259 |

Detector repeatability at 3 px (mutual nearest neighbours among co-visible keypoints), mean over pairs, and extraction time per image:

| extractor | scale | rotation | viewpoint | illumination | s/img |
|---|---|---|---|---|---|
| sift | 63% | 60% | 51% | 38% | 0.03 |
| dash | 71% | 65% | 58% | 42% | 0.01 |

Homography accuracy: share of pairs with mean corner error <= 5 px, ransac at 3 px threshold.

| config | overall [95% CI] | scale | rotation | viewpoint | illumination | precision | matches |
|---|---|---|---|---|---|---|---|
| dash+ratio0.8 | 96 [92-99] | 83 | 100 | 100 | 100 | 96% | 495 |
| dash+ratio0.9 | 95 [91-98] | 83 | 100 | 100 | 97 | 89% | 552 |
| sift+ratio0.8 | 94 [90-98] | 80 | 100 | 100 | 97 | 88% | 259 |
| sift+ratio0.9 | 92 [88-97] | 77 | 100 | 100 | 93 | 77% | 298 |

Detector repeatability at 3 px (mutual nearest neighbours among co-visible keypoints), mean over pairs, and extraction time per image:

| extractor | scale | rotation | viewpoint | illumination | s/img |
|---|---|---|---|---|---|
| sift | 63% | 60% | 51% | 38% | 0.03 |
| dash | 71% | 65% | 58% | 42% | 0.01 |

