# Second test on unseen photos (ETH3D): rules fixed before scoring

Written and committed on 2026-12-24, before any method was run on any ETH3D photo. Only pair counts and camera rolls had been looked at.

**Questions.**
1. Is DASH with viewpoint correction *and* twice the keypoints ("both") better than viewpoint correction alone, and how far is it from ALIKED + LightGlue? The Image Matching Challenge photos cannot answer this: they have been used twice.
2. Where do two baselines that were missing, ORB and DSP-SIFT, stand?
3. What does each part of DASH contribute?

**Data.** ETH3D high-resolution multi-view photos (https://www.eth3d.net, Schoeps et al. 2017): 25 indoor and outdoor scenes, camera positions aligned to laser scans. Used for nothing in this project so far, and unlike the landmark photos before.
Photos are reduced to 1600 px on the long side. Pairs share 0.1 to 0.7 of their 3D points and are turned by at most 30 degrees against each other (some photos were taken with the camera on its side, and all methods here assume upright photos).
At most 100 pairs per scene, drawn with a fixed seed (`src/ssbench/eth3d.py`).
- **Tuning scenes:** door, lounge, pipes, statue, terrace_2. The five that arrived first, because they are the smallest.
- **Test scenes:** the other 20.

**Methods.** No weight or filter setting changes.
- DASH upright, AdaLAM, 8192 keypoints; the same with 16384; with viewpoint correction; with both.
- ALIKED (2048) + LightGlue; ALIKED (2048) with a ratio test; XFeat (4096) + LighterGlue.
- RootSIFT, DSP-SIFT (COLMAP) and ORB (OpenCV), each with a ratio test.
- Steps from SIFT to DASH, all with 8192 keypoints: RootSIFT upright with a ratio test; the same with AdaLAM; DASH's detector with RootSIFT descriptors and AdaLAM; DASH.
  And DASH with one part taken away: a ratio test in place of AdaLAM; an orientation per keypoint in place of upright; 2048 keypoints.

**Chosen on the tuning scenes, for every method alike:** image size (1024 or 1600 px) and PoseLib threshold (0.5, 1, 1.5, 2.5 or 4 px; 1000 to 10000 iterations), by the highest mean of AUC@5, 10 and 20.
RootSIFT, DSP-SIFT and ORB as baselines also choose their keypoint budget (2048 or 8192), and every ratio test chooses its ratio (0.8, 0.9 or 0.95), so that the baselines get more freedom than DASH.

**Score.** AUC@5 of the relative pose error on the 20 test scenes, mean over 3 match orders, 95% intervals from 1000 resamples of the pairs, and from 1000 resamples of whole scenes. Each test pair is scored once per method.

**What counts.**
1. "Both" minus viewpoint correction alone: a gain if the interval over pairs lies above 0.
2. "Both" minus ALIKED + LightGlue: *level* if the interval over pairs lies within -3 to +3, *better* or *worse* if it excludes 0, otherwise *undecided*.
3. A result over pairs whose interval over scenes includes 0 is reported as not sure for other scenes.

**Known imbalances.** DASH has 4 to 8 times ALIKED's keypoints. ETH3D's 3D points, which decide which pairs are drawn, were found with SIFT features, which may favour SIFT-like detectors a little, DASH included.

Whatever comes out goes into `experiments.md`.

## Amendment, before any test scene was scored

- 2026-12-24, 21:25. Seen so far: the four DASH + AdaLAM rows on the five tuning scenes, nothing on the test scenes. The tuning pairs are too easy to separate methods: AUC@5 is 95 or more above 0.3 overlap (126 of 183 pairs),
  and 60 to 75 between 0.1 and 0.2. Changes, for tuning and test alike:
  - Pairs share **0.05 to 0.3** of their 3D points instead of 0.1 to 0.7.
  - That leaves few pairs in the tuning scenes, so the next three by archive size become tuning scenes too: **lecture_room, meadow, terrace**. The test has the other **17 scenes**.
  - The tuning runs use one match order instead of three, to save time (the four rows run by `bench_views` keep three). Test scores still average three.
  The questions, methods, choices and pass rules stay. The tuning results on the first pairs are discarded.

## Third use of these test pairs: the head-to-head on a GPU

- 2026-12-25, written before it ran. The question is **time per pair on the same GPU** for DASH, ALIKED + LightGlue and XFeat, on 21 of the test pairs. No result of it changes DASH.
- With a GPU, one open point can be settled on all 1462 pairs instead of every fourth: is DASH (viewpoint correction, 16384 keypoints) still ahead of ALIKED + LightGlue when that gets 4096 or 8192 keypoints? No setting is chosen from
  the outcome: 1 px for all, as chosen on the tuning scenes, and the intervals are read as before (level within -3 to +3, better or worse if 0 is excluded).
- ALIKED 2048 + LightGlue is scored again as a check: it has to come out near the 86.2 of the first run.
- Methods with new options since then ("everything on": growing and saddle points) are scored once, for information.
- Added after a trial with 3 timing pairs on a T4 and before any score was looked at: ALIKED + LightGlue is also timed with the LightGlue authors' own package, so that the comparison does not depend on how fast kornia's version is.

## Fourth use of these test pairs: AKAZE and SURF

- 2026-12-25, written before either was run on any ETH3D photo. Question: where do AKAZE and SURF stand next to SIFT, ORB and DASH? Nothing in DASH changes with the outcome.
- Same rules as for RootSIFT, DSP-SIFT and ORB: size, budget (2048 or 8192), ratio and threshold are chosen on the 8 tuning scenes, then each is scored once on the 1462 test pairs. SURF comes with 64 or 128 numbers; the better
  one on the tuning scenes is the row called SURF.
- Both use lower detection thresholds than OpenCV's defaults, so that they can fill the budgets. SURF needs an OpenCV built with OPENCV_ENABLE_NONFREE; version 5.0.0 like the package used elsewhere.
- The photos had been deleted and are downloaded and reduced again. RootSIFT and ORB are scored again with their old settings as a check: within 1 point of 77.5 and 37.7, or the new rows are not compared with the old ones.
