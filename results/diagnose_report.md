### COCO held-out crops: Detector repeatability (%), by rotation (deg) (30 images)

| model | 0 | 15 | 30 | 45 | 60 | 90 | 135 | 180 |
|---|---|---|---|---|---|---|---|---|
| sift | 100.0 | 70.5 | 73.5 | 73.1 | 73.2 | 93.2 | 72.4 | 90.9 |
| aliked | 100.0 | 80.8 | 66.8 | 46.0 | 28.3 | 12.9 | 10.5 | 14.1 |
| aliked_rot | 100.0 | 89.7 | 86.4 | 83.8 | 81.5 | 71.7 | 73.2 | 67.4 |
| alikedft_rot3 | 100.0 | 83.4 | 72.8 | 59.7 | 44.4 | 23.1 | 14.0 | 13.5 |
| alikedft_rot4 | 100.0 | 82.5 | 71.7 | 58.4 | 43.8 | 23.2 | 15.5 | 14.5 |

### COCO held-out crops: Detector repeatability (%), by scale of B (30 images)

| model | 0.35 | 0.5 | 0.71 | 1.41 | 2 | 2.83 |
|---|---|---|---|---|---|---|
| sift | 54.9 | 50.5 | 57.1 | 68.9 | 77.0 | 71.3 |
| aliked | 81.6 | 83.9 | 85.8 | 90.7 | 85.1 | 72.4 |
| aliked_rot | 84.0 | 82.2 | 82.4 | 88.2 | 72.0 | 44.4 |
| alikedft_rot3 | 79.4 | 78.9 | 80.6 | 89.4 | 82.0 | 63.5 |
| alikedft_rot4 | 76.4 | 74.8 | 78.4 | 89.1 | 82.6 | 65.3 |

### COCO held-out crops: Descriptor accuracy at ground-truth points (%), by rotation (deg) (30 images)

| model | 0 | 15 | 30 | 45 | 60 | 90 | 135 | 180 |
|---|---|---|---|---|---|---|---|---|
| aliked | 100.0 | 98.4 | 79.4 | 15.3 | 0.8 | 0.3 | 0.2 | 0.7 |
| aliked_rot | 100.0 | 98.8 | 93.1 | 75.9 | 46.9 | 3.6 | 0.5 | 0.6 |
| alikedft_rot3 | 100.0 | 99.5 | 96.9 | 82.4 | 40.7 | 3.6 | 0.3 | 0.6 |
| alikedft_rot4 | 100.0 | 99.5 | 96.6 | 81.8 | 42.8 | 4.1 | 0.3 | 0.6 |

### COCO held-out crops: Descriptor accuracy at ground-truth points (%), by scale of B (30 images)

| model | 0.35 | 0.5 | 0.71 | 1.41 | 2 | 2.83 |
|---|---|---|---|---|---|---|
| aliked | 56.6 | 87.7 | 97.9 | 98.6 | 93.2 | 78.5 |
| aliked_rot | 12.7 | 62.4 | 94.6 | 96.8 | 85.9 | 51.8 |
| alikedft_rot3 | 23.4 | 77.1 | 97.2 | 97.4 | 86.7 | 50.2 |
| alikedft_rot4 | 46.2 | 88.3 | 98.1 | 97.7 | 89.1 | 58.2 |

### COCO held-out crops: Matching score, detector + descriptor (%), by rotation (deg) (30 images)

| model | 0 | 15 | 30 | 45 | 60 | 90 | 135 | 180 |
|---|---|---|---|---|---|---|---|---|
| sift | 100.0 | 67.9 | 71.0 | 70.2 | 70.7 | 93.4 | 69.7 | 91.2 |
| aliked | 100.0 | 79.0 | 47.7 | 5.0 | 0.1 | 0.0 | 0.0 | 0.0 |
| aliked_rot | 100.0 | 88.7 | 80.1 | 61.5 | 32.1 | 1.6 | 0.2 | 0.2 |
| alikedft_rot3 | 100.0 | 82.7 | 68.9 | 44.0 | 13.6 | 0.7 | 0.0 | 0.0 |
| alikedft_rot4 | 100.0 | 81.8 | 67.5 | 42.3 | 14.3 | 0.8 | 0.0 | 0.0 |

### COCO held-out crops: Matching score, detector + descriptor (%), by scale of B (30 images)

| model | 0.35 | 0.5 | 0.71 | 1.41 | 2 | 2.83 |
|---|---|---|---|---|---|---|
| sift | 34.9 | 40.4 | 50.8 | 66.4 | 74.3 | 67.4 |
| aliked | 52.5 | 75.0 | 83.5 | 88.7 | 74.9 | 45.5 |
| aliked_rot | 17.0 | 59.0 | 79.0 | 86.3 | 60.7 | 18.6 |
| alikedft_rot3 | 18.2 | 57.1 | 76.8 | 85.1 | 59.9 | 18.8 |
| alikedft_rot4 | 33.7 | 63.4 | 76.0 | 85.4 | 63.9 | 23.1 |

### COCO held-out crops: steer vs rotation search, descriptor accuracy (%) by residual rotation after the 90-degree step (averaged over k = 1, 2, 3)

| model | method | residual 0 | residual 15 | residual 30 |
|---|---|---|---|---|
| aliked | search | 100.0 | 98.4 | 79.4 |
| aliked | steer | 96.4 | 93.6 | 67.2 |
| aliked | none | 0.4 | 0.4 | 0.4 |
| aliked_rot | search | 100.0 | 98.8 | 93.1 |
| aliked_rot | steer | 97.4 | 95.8 | 86.3 |
| aliked_rot | none | 2.3 | 3.1 | 14.0 |
| alikedft_rot3 | search | 100.0 | 99.5 | 96.9 |
| alikedft_rot3 | steer | 97.6 | 96.6 | 87.8 |
| alikedft_rot3 | none | 2.1 | 2.5 | 11.9 |
| alikedft_rot4 | search | 100.0 | 99.5 | 96.6 |
| alikedft_rot4 | steer | 97.4 | 96.3 | 86.8 |
| alikedft_rot4 | none | 2.2 | 2.7 | 12.3 |

### MegaDepth photos: Detector repeatability (%), by rotation (deg) (30 images)

| model | 0 | 15 | 30 | 45 | 60 | 90 | 135 | 180 |
|---|---|---|---|---|---|---|---|---|
| sift | 100.0 | 73.3 | 75.4 | 75.6 | 75.8 | 92.5 | 75.4 | 90.8 |
| aliked | 100.0 | 81.8 | 68.8 | 46.1 | 26.1 | 13.3 | 11.7 | 16.6 |
| aliked_rot | 100.0 | 86.5 | 80.0 | 78.7 | 77.8 | 64.9 | 59.9 | 58.4 |
| alikedft_rot3 | 100.0 | 84.5 | 73.8 | 65.2 | 50.2 | 19.1 | 10.7 | 10.9 |
| alikedft_rot4 | 100.0 | 83.9 | 74.1 | 64.3 | 49.1 | 19.6 | 11.6 | 11.4 |

### MegaDepth photos: Detector repeatability (%), by scale of B (30 images)

| model | 0.35 | 0.5 | 0.71 | 1.41 | 2 | 2.83 |
|---|---|---|---|---|---|---|
| sift | 56.3 | 53.4 | 59.8 | 71.3 | 74.2 | 64.6 |
| aliked | 84.6 | 83.3 | 86.0 | 89.0 | 85.4 | 79.5 |
| aliked_rot | 85.5 | 83.7 | 85.5 | 88.6 | 82.2 | 65.8 |
| alikedft_rot3 | 85.2 | 83.5 | 84.0 | 89.1 | 80.9 | 62.4 |
| alikedft_rot4 | 82.8 | 80.7 | 82.2 | 88.5 | 81.1 | 63.4 |

### MegaDepth photos: Descriptor accuracy at ground-truth points (%), by rotation (deg) (30 images)

| model | 0 | 15 | 30 | 45 | 60 | 90 | 135 | 180 |
|---|---|---|---|---|---|---|---|---|
| aliked | 100.0 | 99.0 | 85.8 | 21.4 | 0.6 | 0.3 | 0.2 | 0.5 |
| aliked_rot | 100.0 | 99.1 | 97.1 | 92.1 | 78.3 | 4.4 | 0.4 | 0.5 |
| alikedft_rot3 | 100.0 | 99.4 | 98.8 | 95.6 | 67.8 | 3.9 | 0.3 | 0.3 |
| alikedft_rot4 | 100.0 | 99.4 | 98.7 | 95.4 | 67.8 | 3.4 | 0.4 | 0.3 |

### MegaDepth photos: Descriptor accuracy at ground-truth points (%), by scale of B (30 images)

| model | 0.35 | 0.5 | 0.71 | 1.41 | 2 | 2.83 |
|---|---|---|---|---|---|---|
| aliked | 57.5 | 89.3 | 98.5 | 99.3 | 97.6 | 94.9 |
| aliked_rot | 17.5 | 66.0 | 95.9 | 98.1 | 93.7 | 80.6 |
| alikedft_rot3 | 25.0 | 75.2 | 97.5 | 98.3 | 91.9 | 69.2 |
| alikedft_rot4 | 42.6 | 85.2 | 98.1 | 98.6 | 93.7 | 74.7 |

### MegaDepth photos: Matching score, detector + descriptor (%), by rotation (deg) (30 images)

| model | 0 | 15 | 30 | 45 | 60 | 90 | 135 | 180 |
|---|---|---|---|---|---|---|---|---|
| sift | 100.0 | 70.4 | 72.3 | 72.1 | 72.6 | 92.7 | 72.2 | 91.0 |
| aliked | 100.0 | 80.4 | 55.5 | 6.4 | 0.0 | 0.0 | 0.0 | 0.1 |
| aliked_rot | 100.0 | 85.7 | 77.5 | 71.9 | 57.7 | 1.4 | 0.2 | 0.4 |
| alikedft_rot3 | 100.0 | 83.6 | 71.9 | 59.9 | 27.7 | 0.3 | 0.0 | 0.0 |
| alikedft_rot4 | 100.0 | 82.9 | 71.8 | 58.8 | 26.8 | 0.2 | 0.0 | 0.0 |

### MegaDepth photos: Matching score, detector + descriptor (%), by scale of B (30 images)

| model | 0.35 | 0.5 | 0.71 | 1.41 | 2 | 2.83 |
|---|---|---|---|---|---|---|
| sift | 38.1 | 43.7 | 53.6 | 68.7 | 71.0 | 61.0 |
| aliked | 47.3 | 73.0 | 84.0 | 88.2 | 82.2 | 71.1 |
| aliked_rot | 17.3 | 56.6 | 81.5 | 86.5 | 75.1 | 50.5 |
| alikedft_rot3 | 19.8 | 61.5 | 81.0 | 86.7 | 68.3 | 30.1 |
| alikedft_rot4 | 34.0 | 67.3 | 80.1 | 86.3 | 70.5 | 35.9 |

### MegaDepth photos: steer vs rotation search, descriptor accuracy (%) by residual rotation after the 90-degree step (averaged over k = 1, 2, 3)

| model | method | residual 0 | residual 15 | residual 30 |
|---|---|---|---|---|
| aliked | search | 100.0 | 99.0 | 85.8 |
| aliked | steer | 95.5 | 91.4 | 60.4 |
| aliked | none | 0.3 | 0.3 | 0.4 |
| aliked_rot | search | 100.0 | 99.1 | 97.1 |
| aliked_rot | steer | 96.8 | 94.5 | 73.2 |
| aliked_rot | none | 2.9 | 5.7 | 26.3 |
| alikedft_rot3 | search | 100.0 | 99.4 | 98.8 |
| alikedft_rot3 | steer | 98.0 | 96.8 | 82.7 |
| alikedft_rot3 | none | 2.4 | 3.7 | 23.7 |
| alikedft_rot4 | search | 100.0 | 99.4 | 98.7 |
| alikedft_rot4 | steer | 98.0 | 96.5 | 81.0 |
| alikedft_rot4 | none | 2.3 | 4.1 | 24.2 |

