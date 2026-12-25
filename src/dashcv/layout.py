"""Pooling layouts: which pixels of the 16x16 patch feed which descriptor cell."""
import numpy as np
P = 16

def _grid():
    c = np.arange(P) - (P - 1) / 2
    return np.meshgrid(c, c)  # x, y in samples, centre 0

def cartesian(n=4, window=0.6):
    """n x n bilinear cells (as in SIFT) under a Gaussian window (fraction of the width)."""
    x, y = _grid(); s = P / n
    c = (np.arange(n) - (n - 1) / 2) * s
    g = np.exp(-(x**2 + y**2) / (2 * (window * P) ** 2))
    out = [np.clip(1 - abs(x - cx) / s, 0, None) * np.clip(1 - abs(y - cy) / s, 0, None) * g for cy in c for cx in c]
    return np.array(out, np.float32).reshape(-1, P * P)

def polar(rings=((0.0, 1), (3.4, 8), (6.6, 8))):
    """Gaussian cells on rings around the keypoint; used with gradients measured from the radial direction."""
    x, y = _grid(); out = []
    for r, n in rings:
        sg = 1.3 if r == 0 else 0.42 * 2 * np.pi * r / n
        for k in range(n):
            t = 2 * np.pi * k / n
            out.append(np.exp(-((x - r * np.cos(t)) ** 2 + (y - r * np.sin(t)) ** 2) / (2 * sg**2)))
    out = np.array(out, np.float32).reshape(-1, P * P); out[out < 0.02] = 0
    return out / out.sum(1, keepdims=True) * (P * P / 16)

LAYOUTS = {"cart": (cartesian(), 16), "polar": (polar(), 0), "both": (np.vstack([cartesian(), polar()]), 16)}
