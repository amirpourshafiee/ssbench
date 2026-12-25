# Test on unseen data: rules fixed before scoring

Written and committed on 2026-12-24, before any score on the test sets existed. The files of the test sets were still downloading.

**Question.** On MegaDepth-1500, DASH (see `dash_design.md`) equals ALIKED + LightGlue. MegaDepth-1500 also informed DASH's design. Does this hold on photos that informed nothing?

**Data.** Image Matching Challenge 2021 with public ground truth.
- PhotoTourism test: 9 landmarks, 100 photos each. None is in MegaDepth-1500. **This is the main test.**
- PragueParks test: video frames of parks, a kind of scene that DASH never saw. Reported on its own.
- 200 pairs per scene, drawn with a fixed seed from the challenge's pairs with co-visibility of at least 0.1 (`src/ssbench/imc.py`).

**Methods**, unchanged from round thirteen: DASH upright (up to 8192 keypoints) + AdaLAM; DASH 3D-trained (2048) + AdaLAM; XFeat sparse (4096), XFeat* (10000), XFeat (4096) + LighterGlue; ALIKED (2048) with ratio 0.9, and with LightGlue; RootSIFT (2048) with ratio 0.8.
No weight, filter setting or keypoint budget changes.

**Chosen on validation photos, for every method alike:** the image size (1024 or 1600 px on the long side) and the PoseLib threshold (0.5, 1, 1.5, 2.5 or 4 px; 1000 to 10000 iterations), by the highest mean of AUC@5, 10 and 20.
For PhotoTourism on the challenge's validation scenes Sacre Coeur and Reichstag (its third, St Peter's Square, is a MegaDepth-1500 scene and is left out); for PragueParks on its own validation scenes.

**Score.** AUC@5 of the relative pose error, mean over 3 match orders, 95% intervals from 1000 resamples of the pairs. As a harder check also from resamples of whole scenes, because pairs of one scene are related.

**What counts, on PhotoTourism test:**
1. DASH (8192) against ALIKED + LightGlue. *Level* if the 95% interval of the difference lies within -3 to +3; *better* or *worse* if the interval excludes 0; otherwise *undecided*. An interval inside -3 to +3 that also excludes 0 is reported as both.
2. DASH (8192) against the best XFeat variant: *better* if the interval lies above 0.

**Known imbalances.** DASH has four times ALIKED's keypoints. ALIKED, LightGlue and XFeat were trained on MegaDepth, which shows landmarks of the same kind, perhaps some of the same ones; DASH upright was fitted on COCO photos only.

The test sets are scored once. Whatever comes out goes into `experiments.md`.

## Amendments, also before scoring

- 2026-12-24, 09:05. The PhotoTourism test archive on the server (dated October 2022, md5 9a783bc3b8783df7c2b8c2f99a14cc0a) differs from the md5 published in 2021. It unpacks without errors and holds nine scenes.
  Six photos are missing (London Bridge 1, Florence Cathedral 2, Piazza San Marco 3). Pairs that need them are removed before drawing.
- 2026-12-24, 18:05, **after** the test sets were scored. Second look: viewpoint correction (`DashPairMatcher(views=True)`, round fourteen) was built in parallel, with settings fixed on MegaDepth scenes and without
  sight of these photos. It is scored here once with those settings, at the image size and threshold already chosen for plain DASH (1600 px and 2.5 px; PragueParks 1024 px and 4 px), next to plain DASH and to DASH with twice the
  keypoints. Main question: viewpoint correction minus plain DASH on PhotoTourism, AUC@5. It counts as a gain if the 95% interval over pairs lies above 0. Because the other results were known, it is weaker evidence than the first look.
