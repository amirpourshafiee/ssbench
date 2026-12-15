Homography accuracy: share of pairs with mean corner error <= 5 px, magsac at 3 px threshold.

| config | overall [95% CI] | scale | rotation | viewpoint | illumination | precision | matches |
|---|---|---|---|---|---|---|---|
| rootsift+ratio0.9 | 95 [91-98] | 87 | 100 | 100 | 93 | 79% | 300 |
| rootsift+ratio0.8 | 94 [89-98] | 83 | 100 | 100 | 93 | 91% | 262 |
| sift+ratio0.8 | 93 [88-98] | 80 | 100 | 100 | 93 | 88% | 259 |
| sift+ratio0.9 | 92 [88-97] | 73 | 100 | 100 | 97 | 77% | 298 |
| rootsift+lightglue | 92 [88-97] | 73 | 100 | 100 | 97 | 96% | 301 |
| aliked+lightglue | 75 [67-82] | 57 | 47 | 100 | 97 | 77% | 166 |
| disk+lightglue | 72 [63-79] | 60 | 30 | 100 | 97 | 76% | 561 |
| aliked+ratio0.9 | 63 [54-72] | 40 | 13 | 100 | 100 | 65% | 130 |
| disk+ratio0.9 | 58 [50-67] | 33 | 7 | 100 | 93 | 65% | 395 |
| aliked+ratio0.8 | 57 [48-66] | 20 | 7 | 100 | 100 | 80% | 105 |
| disk+ratio0.8 | 53 [45-62] | 13 | 7 | 100 | 93 | 88% | 293 |

Detector repeatability at 3 px (mutual nearest neighbours among co-visible keypoints), mean over pairs, and extraction time per image:

| extractor | scale | rotation | viewpoint | illumination | s/img |
|---|---|---|---|---|---|
| sift | 63% | 60% | 51% | 38% | 0.03 |
| rootsift | 63% | 60% | 51% | 38% | 0.03 |
| disk | 64% | 48% | 78% | 64% | 0.70 |
| aliked | 69% | 30% | 80% | 70% | 0.25 |

Homography accuracy: share of pairs with mean corner error <= 2 px, magsac at 3 px threshold.

| config | overall [95% CI] | scale | rotation | viewpoint | illumination | precision | matches |
|---|---|---|---|---|---|---|---|
| rootsift+ratio0.8 | 89 [83-94] | 70 | 100 | 97 | 90 | 91% | 262 |
| rootsift+lightglue | 88 [82-94] | 63 | 100 | 100 | 90 | 96% | 301 |
| sift+ratio0.9 | 88 [82-92] | 63 | 100 | 97 | 90 | 77% | 298 |
| rootsift+ratio0.9 | 88 [82-93] | 67 | 100 | 97 | 87 | 79% | 300 |
| sift+ratio0.8 | 87 [81-92] | 67 | 100 | 97 | 83 | 88% | 259 |
| disk+lightglue | 66 [57-74] | 43 | 27 | 100 | 93 | 76% | 561 |
| aliked+lightglue | 62 [53-70] | 40 | 17 | 97 | 93 | 77% | 166 |
| aliked+ratio0.9 | 56 [47-64] | 23 | 10 | 93 | 97 | 65% | 130 |
| disk+ratio0.9 | 55 [47-64] | 20 | 7 | 100 | 93 | 65% | 395 |
| disk+ratio0.8 | 52 [44-61] | 13 | 7 | 97 | 93 | 88% | 293 |
| aliked+ratio0.8 | 51 [42-59] | 10 | 7 | 97 | 90 | 80% | 105 |

Detector repeatability at 3 px (mutual nearest neighbours among co-visible keypoints), mean over pairs, and extraction time per image:

| extractor | scale | rotation | viewpoint | illumination | s/img |
|---|---|---|---|---|---|
| sift | 63% | 60% | 51% | 38% | 0.03 |
| rootsift | 63% | 60% | 51% | 38% | 0.03 |
| disk | 64% | 48% | 78% | 64% | 0.70 |
| aliked | 69% | 30% | 80% | 70% | 0.25 |

Homography accuracy: share of pairs with mean corner error <= 5 px, ransac at 3 px threshold.

| config | overall [95% CI] | scale | rotation | viewpoint | illumination | precision | matches |
|---|---|---|---|---|---|---|---|
| sift+ratio0.8 | 94 [90-98] | 80 | 100 | 100 | 97 | 88% | 259 |
| rootsift+ratio0.8 | 94 [89-98] | 83 | 100 | 100 | 93 | 91% | 262 |
| rootsift+ratio0.9 | 93 [88-98] | 80 | 100 | 100 | 93 | 79% | 300 |
| sift+ratio0.9 | 92 [88-97] | 77 | 100 | 100 | 93 | 77% | 298 |
| rootsift+lightglue | 92 [87-97] | 73 | 100 | 100 | 93 | 96% | 301 |
| disk+lightglue | 70 [62-78] | 57 | 27 | 100 | 97 | 76% | 561 |
| aliked+lightglue | 68 [58-76] | 47 | 33 | 100 | 90 | 77% | 166 |
| aliked+ratio0.9 | 65 [57-73] | 47 | 13 | 100 | 100 | 65% | 130 |
| disk+ratio0.9 | 58 [49-67] | 30 | 7 | 100 | 97 | 65% | 395 |
| aliked+ratio0.8 | 55 [47-63] | 17 | 7 | 100 | 97 | 80% | 105 |
| disk+ratio0.8 | 52 [44-62] | 13 | 7 | 100 | 90 | 88% | 293 |

Detector repeatability at 3 px (mutual nearest neighbours among co-visible keypoints), mean over pairs, and extraction time per image:

| extractor | scale | rotation | viewpoint | illumination | s/img |
|---|---|---|---|---|---|
| sift | 63% | 60% | 51% | 38% | 0.03 |
| rootsift | 63% | 60% | 51% | 38% | 0.03 |
| disk | 64% | 48% | 78% | 64% | 0.70 |
| aliked | 69% | 30% | 80% | 70% | 0.25 |

