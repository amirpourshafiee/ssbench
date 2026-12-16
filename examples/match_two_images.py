"""Match two photos with the best pipeline from this repository and draw the inlier matches.

    PYTHONPATH=src python examples/match_two_images.py image0.jpg image1.jpg --out matches.jpg

Works for any in-plane rotation between the photos. Prints the chosen rotation and the inlier count of a fundamental matrix
estimated with MAGSAC++.
"""
import argparse

import cv2
import numpy as np

from ssbench.features import load_image
from ssbench.pipeline import RotationRobustMatcher


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image0")
    ap.add_argument("image1")
    ap.add_argument("--max-side", type=int, default=640)
    ap.add_argument("--out", default="matches.jpg")
    a = ap.parse_args()
    img0, _ = load_image(a.image0, a.max_side)
    img1, _ = load_image(a.image1, a.max_side)
    k0, k1, info = RotationRobustMatcher().match(img0, img1)
    inl = np.zeros(len(k0), bool)
    if len(k0) >= 8:
        _, mask = cv2.findFundamentalMat(k0, k1, cv2.USAC_MAGSAC, 1.0, 0.999, 10000)
        inl = mask.ravel().astype(bool) if mask is not None else inl
    print(f"{info['n_matches']} matches, {inl.sum()} inliers, second image turned {info['rotation_deg']:.0f} degrees before description")
    kp0 = [cv2.KeyPoint(float(x), float(y), 3) for x, y in k0[inl]]
    kp1 = [cv2.KeyPoint(float(x), float(y), 3) for x, y in k1[inl]]
    dm = [cv2.DMatch(i, i, 0) for i in range(len(kp0))]
    vis = cv2.drawMatches(cv2.cvtColor(img0, cv2.COLOR_RGB2BGR), kp0, cv2.cvtColor(img1, cv2.COLOR_RGB2BGR), kp1, dm, None,
                          matchColor=(80, 200, 80), flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    cv2.imwrite(a.out, vis)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
