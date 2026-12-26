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

## Third look: saddle points and match growing (committed on 2026-12-25, before any of these scores existed)

**What is tested.** Two options of `DashPairMatcher`, described in round seventeen of `experiments.md`: `saddles=True` fills the keypoint budget with saddle points where a photo has too few blobs, and `grow=True` lines up patches
to make matches more exact and to find up to 2000 more keypoints per photo. Nothing is learned from data. Code and settings are those of the commit that adds this section.

**What the settings were chosen on.** Eight MegaDepth scenes outside every benchmark, six TUM RGB-D indoor sequences, and the challenge's validation photos. At benchmark size (1600 px) the tuning pairs gave:
twice the keypoints +4.6 over plain DASH, and growing +2.0 [+0.2, +3.6] on top of that. Saddle points added nothing there, because blobs already filled the budget.

**Data.** PhotoTourism test (main set), PragueParks test, and all 1500 pairs each of MegaDepth-1500 and ScanNet-1500.

**Methods**, next to the stored results of plain DASH, twice the keypoints and viewpoint correction for the same pairs and match orders (24 stored scores per set were run again first, and came out the same):

1. growing at the usual budget (8192 keypoints; ScanNet 4096)
2. twice the keypoints with saddle points
3. twice the keypoints with saddle points and growing: **the main method**
4. the same with viewpoint correction, for the best accuracy DASH can reach on a CPU

Photo sizes, pose estimators and thresholds are those of plain DASH in rounds fourteen and fifteen: PoseLib at 2.5 px (MegaDepth and PhotoTourism), 4.5 px (ScanNet) and 4 px (PragueParks); on MegaDepth also MAGSAC++ at 0.25 px.
On the tuning and validation photos other thresholds moved the main method by about 1 point at most.

**What counts.** Main question: method 3 minus twice the keypoints, AUC@5, on PhotoTourism. Both use the same keypoint budget, so the difference is what the two options add. It is a *gain* if the 95% interval over pairs lies above 0, a *loss* if it
lies below, otherwise *undecided*. The same rule is applied to each other set on its own. On MegaDepth a gain has to hold under both estimators. Intervals over whole scenes are reported too.
Secondary: method 1 minus plain DASH; method 2 minus twice the keypoints; methods 3 and 4 minus ALIKED + LightGlue and XFeat + LighterGlue as stored.

**How much weight it carries.** This is the third use of the challenge's photos, and MegaDepth-1500 and ScanNet-1500 were used in many rounds. None of them informed these two options, but their results for plain DASH were known. The sets are scored once.

**Added after scoring, 2026-12-25.** The baselines above lack viewpoint correction with twice the keypoints ("both"), which round sixteen meanwhile found to be DASH's best setting. It was scored on the same pairs, with the same code, estimators and
match orders, to show what the two options add to it. It is a baseline and decided nothing.

## Fourth look: `fast=True` (committed on 2026-12-25, before any of these scores existed)

**What is tested.** `DashPairMatcher(fast=True)`, round nineteen of `experiments.md`: short-list matching and a 16-bit projection. The purpose is speed, so the question is whether accuracy is lost, not whether it is gained.
Code and settings are those of the commit before this one. They were chosen on MegaDepth scenes outside the benchmarks, TUM indoor sequences and the challenge's validation photos.

**Data.** PhotoTourism test (main set), PragueParks test, and all 1500 pairs each of MegaDepth-1500 and ScanNet-1500, each scored once.

**Methods.** Plain DASH + AdaLAM, and twice the keypoints, both with `fast=True`, minus the stored results of the same methods without it: same pairs, match orders, photo sizes, pose estimators and thresholds as in rounds fourteen and
fifteen. First the stored scores of 24 pairs per set have to come out the same with the present code.

**What counts.** Plain DASH, AUC@5, 95% interval over pairs. `fast=True` is good enough to be the default if the interval's lower end is above -0.5 on PhotoTourism and above -1.0 on each other set (on MegaDepth under both estimators).
Otherwise it stays an option. Twice the keypoints is secondary, as are intervals over whole scenes. Speed on ARM is a separate condition: there it must not be slower.

**Outcome, added after scoring, 2026-12-25.** Not met: PhotoTourism -0.37 [-0.90, +0.16], and MegaDepth with MAGSAC++ -0.30 [-1.01, +0.41]. `fast=True` stays an option. All 240 stored scores that were run again came out the same.
