# Learned features against SIFT, and six rounds of trying to make them rotation robust on a CPU

*Amir Pourshafiee, December 2026. Code, data handling and every number: [github.com/amirpourshafiee/ssbench](https://github.com/amirpourshafiee/ssbench).*

## The question

SIFT is 25 years old and still a default in many vision pipelines. Learned detectors and matchers are widely reported to beat it on
two-view geometry. I wanted to check that claim myself, find out where the gain comes from, and see whether a learned model can also
match SIFT's rotation and scale invariance without a GPU.

## The baseline is not close

On all 1500 pairs of MegaDepth-1500, ALIKED with the LightGlue matcher scores 63.5 pose AUC@5 against SIFT's 36.5. The paired 95% interval
is +24.9 to +29.1 points. Swapping stages one at a time shows that the matcher and the features each contribute. LightGlue adds 15 points
to RootSIFT, and ALIKED adds about 14 points over RootSIFT with the same ratio test.

## Rotation breaks the learned model, and a cheap search mends it

Rotate the second image at random and stock ALIKED drops to 14.7. SIFT is unaffected by construction. Describing the second image at four
90-degree turns and keeping the turn with the most matches brings ALIKED back to 46.3. The leftover rotation is at most 45 degrees, which
the network tolerates. The ALIKED authors' rotation-trained weights reach 51.6, with no detectable loss against the unrotated pair.

## What training on a CPU could and could not add

My first two fine-tunes made things worse. Diagnostics with exact ground truth explained why. The descriptor had improved, but the
detector had become much less repeatable under rotation, because I had distilled its scores from an upright teacher. Pairing the authors'
detector with my descriptor recovered the loss. A third fine-tune therefore trained only the descriptor on the authors' frozen detector.
It is the best point estimate (54.4), but it is within noise of the authors' weights.

The most useful practical result is cheaper rotation handling. A linear map (a "steerer") predicts how descriptors change under a
90-degree turn. Used on its own, it loses 9 to 22 points. Used only to choose the turn, followed by one real re-description, it matches
the full search at half the network passes.

## Negative results worth keeping

- Classical detector techniques (rotation pooling, scale-space extrema, sub-pixel fitting, edge rejection, spatial spreading) raised
  repeatability on every diagnostic, then lowered pose accuracy by 5 to 7 points. Repeatability at 3 px does not predict pose accuracy
  at a 0.25 px threshold.
- Post-match sub-pixel refinement gained 5 to 10 points on the development pairs and nothing on fresh pairs. Without a held-out set,
  I would have reported a win.
- SIFT still wins on 2x to 4x zoom (88% against 68%). The zoomed-in image has too little detail left for the learned models.

## Method notes

Every setting was chosen on development pairs and reported on fresh pairs that share none of them, with the pose-estimation threshold
fixed in advance. Every comparison is a paired bootstrap over the same pairs. The real-photo rotation evidence is 60 + 60 pairs from two
scenes, so differences under about 8 points are not separable. That is the main limit, and the next step with a GPU would be more pairs,
retraining LightGlue for the new descriptor, and training on real correspondences.
