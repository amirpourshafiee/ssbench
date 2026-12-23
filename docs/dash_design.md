# Hypotheses (written 2026-12-22, before the literature review or any code)

Baseline: OpenCV SIFT and RootSIFT, same images, same matcher, same thread count.
"More features" alone is not a win: any detector gives more if the threshold drops.
So every claim is tested at an equal keypoint budget as well as at native settings.

| # | Hypothesis | Refuted if |
|---|---|---|
| H1 | Determinant-of-Hessian (DoH) extrema repeat better than SIFT's Difference-of-Gaussians (DoG) extrema, because DoH rejects edges by itself | repeatability at equal budget is not higher |
| H2 | SIFT oversamples scale. A pyramid that shrinks at every scale step costs a fraction and loses little | repeatability drops by more than 2 points versus full-resolution octaves |
| H3 | SIFT's fixed contrast threshold starves dark or flat regions. Ranking plus spatial balancing gives more inliers for the same budget | inliers do not rise, or homography accuracy falls |
| H4 | The descriptor is the main bottleneck, not the detector. Pooling gradients over two or more support sizes, then applying a learned linear projection, beats RootSIFT on identical keypoints | matching accuracy on identical keypoints is not higher |
| H5 | Resampling a small rotated patch and pooling with fixed weights is much cheaper than SIFT's per-pixel histogram voting | end-to-end extraction is not at least 2x faster on one CPU thread |
| H6 | 8-bit quantisation costs under 1 point of accuracy and makes matching much faster | loss over 1 point |
| H7 | Where I expect to lose: large scale change (fewer scale samples) and large in-plane rotation (orientation errors) | - |

## Design changes after the literature review (still before any benchmark)

* Lindeberg (JMIV 2015) reports det-Hessian among the best operators for matching under perspective change, better than DoG. Supports H1. We also keep *saddles* (det < 0 extrema), which plain det-Hessian detectors discard, and use the class (dark blob, bright blob, saddle) to partition matching.
* DSP-SIFT (Dong and Soatto, CVPR 2015) averages histograms over many support sizes. Schoenberger et al. (CVPR 2017) found it very competitive in reconstruction. We keep 3 supports, but concatenate rather than average, so the projection learns the mix.
* Mukundan et al. (IJCV 2019) show whitening is where hand-crafted descriptors gain most, and that supervised whitening overfits its training set. So the within-class covariance is shrunk, and the training images are disjoint from every benchmark.
* Jin et al. (IJCV 2021) show accuracy tracks feature count and that thresholds must be tuned per method. So we report equal budgets and tune the ratio threshold separately for SIFT.

## Verdicts

Development data unless marked "test". Pose AUC on 200 pairs moves by a few points from noise, so small differences there mean little.

| # | Verdict | Evidence |
|---|---|---|
| H1 | Supported, modestly | Same pyramid, same budget: DoH repeatability 0.525, Laplacian 0.499. Pose accuracy is not better. Saddles, added after the review, raised neither inliers nor accuracy reliably and localised worse in 3D, so they are off by default |
| H2 | Refuted as stated | Halving early (blur of 1 pixel) dropped repeatability from 0.525 to 0.495 and pose AUC@10 from 73.7 to 68.8, through aliasing. Three extra full-resolution levels fix it. SIFT's 2x image doubling is still unnecessary: 0.518 |
| H3 | Inconclusive, left off | Grid balancing lowered repeatability (0.525 to 0.518). Homography AUC@3 rose (57.3 to 59.0), pose AUC@10 fell (73.7 to 72.7) |
| H4 | Supported, strongest effect | Same DoG keypoints, test: correct matches 498 to 550 (HPatches), pose AUC@10 67.1 to 70.8 |
| H5 | Supported | Test images, one thread: 4.3x at 2,048 keypoints, 3.2x at the 8,000 cap, 2.4x at default settings |
| H6 | Supported on accuracy | int8 and float are within noise. Partitioning by blob sign roughly halves matching time with no accuracy change |
| H7 | Not observed | DASH also degrades, but keeps more correct matches than RootSIFT at every rotation and zoom except the trivial identity zoom |
