import cv2
import numpy as np
import pytest


@pytest.mark.slow
@pytest.mark.parametrize("steer", [True, False])
def test_best_pipeline_matches_a_rotated_copy_consistently(steer):
    from ssbench.pipeline import RotationRobustMatcher
    from ssbench.rotation_tta import rotate_image
    rng = np.random.default_rng(0)
    img = cv2.GaussianBlur((rng.random((240, 320, 3)) * 255).astype(np.uint8), (0, 0), 1.5)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    rot, M = rotate_image(img, 130.0)
    k0, k1, info = RotationRobustMatcher(steer=steer).match(img, rot)
    assert info["n_matches"] >= 30
    err = np.linalg.norm(k0 @ M[:, :2].T + M[:, 2] - k1, axis=1)
    assert np.mean(err < 3) > 0.8  # the matches agree with the known rotation
    # undoing a 130 degree turn needs 230 degrees; the nearest 90-degree candidate is 270 (40 degrees away), not 180 (50 away)
    assert info["rotation_deg"] == 270.0
