Homography accuracy: share of pairs with mean corner error <= 5 px, magsac at 3 px threshold.

| config | overall [95% CI] | scale | rotation | viewpoint | illumination | precision | matches |
|---|---|---|---|---|---|---|---|
| rootsift+ratio0.9 | 95 [90-100] | 87 | 100 | 100 | 93 | 78% | 296 |
| sift+ratio0.9 | 92 [85-98] | 67 | 100 | 100 | 100 | 76% | 295 |
| sift+ratio0.8 | 92 [85-98] | 73 | 100 | 100 | 93 | 88% | 256 |
| rootsift+ratio0.8 | 92 [85-98] | 73 | 100 | 100 | 93 | 91% | 258 |
| rootsift+lightglue | 92 [85-98] | 67 | 100 | 100 | 100 | 96% | 303 |
| keynet+ratio0.9 | 87 [78-95] | 53 | 100 | 100 | 93 | 79% | 218 |
| keynet+ratio0.8 | 85 [75-93] | 53 | 93 | 100 | 93 | 83% | 176 |
| aliked+lightglue | 77 [67-87] | 60 | 53 | 100 | 93 | 78% | 168 |
| disk+lightglue | 70 [58-82] | 60 | 27 | 100 | 93 | 75% | 567 |
| aliked+ratio0.9 | 62 [48-73] | 33 | 13 | 100 | 100 | 64% | 125 |
| aliked+ratio0.8 | 58 [47-72] | 33 | 0 | 100 | 100 | 79% | 101 |
| disk+ratio0.9 | 55 [42-67] | 27 | 0 | 100 | 93 | 66% | 378 |
| disk+ratio0.8 | 53 [40-67] | 20 | 0 | 100 | 93 | 88% | 278 |
| dedode+ratio0.9 | 47 [35-58] | 20 | 13 | 93 | 60 | 70% | 94 |
| dedode+ratio0.8 | 37 [25-50] | 13 | 0 | 80 | 53 | 89% | 42 |

Detector repeatability at 3 px (mutual nearest neighbours among co-visible keypoints), mean over pairs, and extraction time per image:

| extractor | scale | rotation | viewpoint | illumination | s/img |
|---|---|---|---|---|---|
| sift | 65% | 60% | 49% | 39% | 0.03 |
| rootsift | 65% | 60% | 49% | 39% | 0.03 |
| disk | 64% | 48% | 80% | 65% | 0.70 |
| aliked | 74% | 27% | 78% | 72% | 0.25 |
| keynet | 47% | 28% | 49% | 39% | 2.95 |
| dedode | 53% | 46% | 48% | 28% | 2.79 |

Homography accuracy: share of pairs with mean corner error <= 2 px, magsac at 3 px threshold.

| config | overall [95% CI] | scale | rotation | viewpoint | illumination | precision | matches |
|---|---|---|---|---|---|---|---|
| rootsift+lightglue | 90 [82-97] | 60 | 100 | 100 | 100 | 96% | 303 |
| rootsift+ratio0.8 | 88 [80-95] | 67 | 100 | 93 | 93 | 91% | 258 |
| sift+ratio0.9 | 87 [78-95] | 60 | 100 | 93 | 93 | 76% | 295 |
| sift+ratio0.8 | 87 [78-95] | 67 | 100 | 93 | 87 | 88% | 256 |
| rootsift+ratio0.9 | 85 [75-93] | 60 | 100 | 93 | 87 | 78% | 296 |
| keynet+ratio0.8 | 67 [55-78] | 47 | 40 | 93 | 87 | 83% | 176 |
| keynet+ratio0.9 | 63 [52-75] | 47 | 27 | 100 | 80 | 79% | 218 |
| disk+lightglue | 63 [52-75] | 40 | 20 | 100 | 93 | 75% | 567 |
| aliked+lightglue | 60 [48-73] | 40 | 13 | 93 | 93 | 78% | 168 |
| aliked+ratio0.9 | 55 [43-67] | 27 | 7 | 93 | 93 | 64% | 125 |
| disk+ratio0.9 | 53 [40-67] | 20 | 0 | 100 | 93 | 66% | 378 |
| disk+ratio0.8 | 52 [40-65] | 20 | 0 | 93 | 93 | 88% | 278 |
| aliked+ratio0.8 | 52 [38-65] | 13 | 0 | 100 | 93 | 79% | 101 |
| dedode+ratio0.9 | 38 [27-52] | 13 | 0 | 87 | 53 | 70% | 94 |
| dedode+ratio0.8 | 28 [18-40] | 13 | 0 | 67 | 33 | 89% | 42 |

Detector repeatability at 3 px (mutual nearest neighbours among co-visible keypoints), mean over pairs, and extraction time per image:

| extractor | scale | rotation | viewpoint | illumination | s/img |
|---|---|---|---|---|---|
| sift | 65% | 60% | 49% | 39% | 0.03 |
| rootsift | 65% | 60% | 49% | 39% | 0.03 |
| disk | 64% | 48% | 80% | 65% | 0.70 |
| aliked | 74% | 27% | 78% | 72% | 0.25 |
| keynet | 47% | 28% | 49% | 39% | 2.95 |
| dedode | 53% | 46% | 48% | 28% | 2.79 |

Homography accuracy: share of pairs with mean corner error <= 5 px, ransac at 3 px threshold.

| config | overall [95% CI] | scale | rotation | viewpoint | illumination | precision | matches |
|---|---|---|---|---|---|---|---|
| sift+ratio0.8 | 93 [87-98] | 73 | 100 | 100 | 100 | 88% | 256 |
| sift+ratio0.9 | 92 [85-98] | 73 | 100 | 100 | 93 | 76% | 295 |
| rootsift+ratio0.9 | 92 [85-98] | 73 | 100 | 100 | 93 | 78% | 296 |
| rootsift+ratio0.8 | 92 [85-98] | 73 | 100 | 100 | 93 | 91% | 258 |
| rootsift+lightglue | 90 [82-97] | 60 | 100 | 100 | 100 | 96% | 303 |
| keynet+ratio0.9 | 83 [73-92] | 53 | 87 | 100 | 93 | 79% | 218 |
| keynet+ratio0.8 | 82 [72-90] | 53 | 93 | 100 | 80 | 83% | 176 |
| disk+lightglue | 68 [57-80] | 53 | 27 | 100 | 93 | 75% | 567 |
| aliked+lightglue | 68 [57-80] | 47 | 33 | 100 | 93 | 78% | 168 |
| aliked+ratio0.9 | 65 [52-77] | 47 | 13 | 100 | 100 | 64% | 125 |
| disk+ratio0.9 | 57 [43-70] | 27 | 0 | 100 | 100 | 66% | 378 |
| aliked+ratio0.8 | 55 [42-68] | 20 | 0 | 100 | 100 | 79% | 101 |
| disk+ratio0.8 | 52 [38-65] | 20 | 0 | 100 | 87 | 88% | 278 |
| dedode+ratio0.9 | 47 [35-58] | 20 | 13 | 93 | 60 | 70% | 94 |
| dedode+ratio0.8 | 37 [25-50] | 13 | 0 | 80 | 53 | 89% | 42 |

Detector repeatability at 3 px (mutual nearest neighbours among co-visible keypoints), mean over pairs, and extraction time per image:

| extractor | scale | rotation | viewpoint | illumination | s/img |
|---|---|---|---|---|---|
| sift | 65% | 60% | 49% | 39% | 0.03 |
| rootsift | 65% | 60% | 49% | 39% | 0.03 |
| disk | 64% | 48% | 80% | 65% | 0.70 |
| aliked | 74% | 27% | 78% | 72% | 0.25 |
| keynet | 47% | 28% | 49% | 39% | 2.95 |
| dedode | 53% | 46% | 48% | 28% | 2.79 |

