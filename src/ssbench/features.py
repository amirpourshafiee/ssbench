"""Keypoint detectors and descriptors behind one interface.

sift     : OpenCV SIFT (Scale-Invariant Feature Transform), Difference of Gaussians detector, 128-d histogram descriptor.
rootsift : same detections, descriptor L1-normalized then square-rooted (Arandjelovic and Zisserman, 2012).
disk     : learned detector and descriptor (kornia port of DISK, trained with reinforcement learning on MegaDepth).
aliked   : learned detector and descriptor (kornia port of ALIKED, n16 variant, differentiable keypoint detection).
dash     : det-Hessian detector on an aliasing-safe pyramid, gradient histograms at 3 support sizes, learned linear projection
           (C++ through scripts/build_native.sh, else a slow NumPy version). dash_rootsift: DASH keypoints with RootSIFT descriptors, usable by LightGlue-SIFT.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch


def configure_threads(value=None):
    """Set the torch CPU thread count from SSBENCH_THREADS (or `value`). Unset, empty or 0 keeps torch's default.

    On Apple Silicon the 4 efficiency cores of an M1 can slow tightly synchronised parallel loops, so
    scripts/run_on_mac.sh passes the number of performance cores.
    """
    raw = os.environ.get("SSBENCH_THREADS", "") if value is None else str(value)
    n = int(raw) if raw.strip() else 0
    if n > 0:
        torch.set_num_threads(n)
        return n
    return None


configure_threads()


@dataclass
class Features:
    keypoints: np.ndarray  # (N, 2) float32, x/y pixel coordinates in the processed image
    descriptors: np.ndarray  # (N, D) float32
    scores: np.ndarray  # (N,) float32, higher is better
    image_size: tuple  # (width, height) of the processed image
    scales: np.ndarray | None = None  # SIFT keypoint size, needed by LightGlue-SIFT
    oris: np.ndarray | None = None  # SIFT orientation in radians, needed by LightGlue-SIFT

    def __len__(self) -> int:
        return len(self.keypoints)


def load_image(path, max_side: int):
    """Read an image as RGB uint8, resized so its long side is max_side. Returns (image, scale)."""
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(path)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    scale = max_side / max(h, w)
    if abs(scale - 1.0) > 1e-9:
        new_size = (max(1, round(w * scale)), max(1, round(h * scale)))
        rgb = cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    # Use the actual per-axis scale so intrinsics stay consistent after rounding.
    return rgb, (rgb.shape[1] / w, rgb.shape[0] / h)


def to_rootsift(desc: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """RootSIFT: L1 normalize, element-wise square root (which makes the L2 norm 1)."""
    d = desc / np.maximum(np.abs(desc).sum(axis=1, keepdims=True), eps)
    d = np.sqrt(np.clip(d, eps, None))
    return (d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), eps)).astype(np.float32)


class SiftExtractor:
    def __init__(self, max_kpts: int = 2048, contrast_threshold: float = 0.02, root: bool = False, upright: bool = False):
        self.name = ("rootsift" if root else "sift") + ("_upright" if upright else "")
        self.root, self.upright = root, upright
        self.sift = cv2.SIFT_create(nfeatures=max_kpts, contrastThreshold=contrast_threshold)

    def extract(self, rgb: np.ndarray) -> Features:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if self.upright:  # one descriptor per place and scale, with the angle set to zero
            seen = {(k.pt, k.size): k for k in self.sift.detect(gray, None)}
            for k in seen.values():
                k.angle = 0.0
            kps, desc = self.sift.compute(gray, list(seen.values())) if seen else ([], None)
        else:
            kps, desc = self.sift.detectAndCompute(gray, None)
        h, w = gray.shape
        if desc is None or len(kps) == 0:
            return Features(np.zeros((0, 2), np.float32), np.zeros((0, 128), np.float32), np.zeros(0, np.float32), (w, h),
                            np.zeros(0, np.float32), np.zeros(0, np.float32))
        desc = desc.astype(np.float32)
        if self.root:
            desc = to_rootsift(desc)
        return Features(
            keypoints=np.array([k.pt for k in kps], dtype=np.float32),
            descriptors=desc,
            scores=np.array([k.response for k in kps], dtype=np.float32),
            image_size=(w, h),
            scales=np.array([k.size for k in kps], dtype=np.float32),
            oris=np.deg2rad(np.array([k.angle for k in kps], dtype=np.float32)),
        )


class DspSiftExtractor:
    """DSP-SIFT (Dong and Soatto 2015: SIFT descriptors averaged over patch sizes) as implemented in COLMAP, with its default settings and RootSIFT normalization."""

    name = "dspsift"

    def __init__(self, max_kpts: int = 2048):
        from .colmap_sift import DspSift

        self.sift = DspSift(max_kpts)

    def extract(self, rgb: np.ndarray) -> Features:
        gray = np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
        k, d = self.sift.extract(gray)
        h, w = gray.shape
        # COLMAP puts the centre of the first pixel at (0.5, 0.5). It returns no detection scores, so rank by scale, as COLMAP does.
        return Features(k[:, :2].astype(np.float32) - 0.5, d.reshape(-1, 128).astype(np.float32), k[:, 2].astype(np.float32), (w, h), 2 * k[:, 2].astype(np.float32), k[:, 3].astype(np.float32))


class OrbExtractor:
    """ORB (OpenCV). The 256 bits become +1/-1 vectors of length 1: squared distances are then Hamming distances divided by 64, so every matcher here applies.
    A ratio r between distances equals a ratio r * r between Hamming distances."""

    name = "orb"

    def __init__(self, max_kpts: int = 2048):
        self.orb = cv2.ORB_create(nfeatures=max_kpts, fastThreshold=5)  # a low threshold, so that ORB can fill large budgets

    def extract(self, rgb: np.ndarray) -> Features:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        kps, d = self.orb.detectAndCompute(gray, None)
        h, w = gray.shape
        d = np.zeros((0, 32), np.uint8) if d is None else d
        c = lambda f, n=(): np.array([f(k) for k in kps], np.float32).reshape(-1, *n)
        return Features(c(lambda k: k.pt, (2,)), (np.unpackbits(d, axis=1).astype(np.float32) * 2 - 1) / 16, c(lambda k: k.response), (w, h), c(lambda k: k.size), np.deg2rad(c(lambda k: k.angle)))


class AkazeExtractor:
    """AKAZE (Alcantarilla et al. 2013, OpenCV): keypoints in a nonlinear scale space and 486-bit M-LDB descriptors, as +1/-1 vectors of length 1 like ORB's."""

    name = "akaze"

    def __init__(self, max_kpts: int = 2048):
        self.max_kpts = max_kpts
        create = getattr(cv2, "AKAZE_create", None) or getattr(getattr(cv2, "xfeatures2d", None), "AKAZE_create", None)
        if create is None:
            raise RuntimeError("AKAZE is not in this OpenCV. From version 5 it needs opencv-contrib-python or opencv-contrib-python-headless")
        self.akaze = create(threshold=5e-5)  # the default, 1e-3, leaves large budgets unfilled

    def extract(self, rgb: np.ndarray) -> Features:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        kps, d = self.akaze.detectAndCompute(gray, None)
        d = np.zeros((0, 61), np.uint8) if d is None else d
        bits = np.unpackbits(d, axis=1, bitorder="little")[:, :486].astype(np.float32)
        return _strongest(kps, (bits * 2 - 1) / np.float32(np.sqrt(486)), gray, self.max_kpts)


class SurfExtractor:
    """SURF (Bay et al. 2006, OpenCV). The usual OpenCV packages leave it out: it needs a build with OPENCV_ENABLE_NONFREE. extended: 128 numbers instead of 64."""

    def __init__(self, max_kpts: int = 2048, extended: bool = False):
        self.name = "surf128" if extended else "surf"
        self.max_kpts, self.dim = max_kpts, 128 if extended else 64
        if not hasattr(cv2, "xfeatures2d"):
            raise RuntimeError("SURF is not in this OpenCV: it needs the contrib modules, built with OPENCV_ENABLE_NONFREE")
        self.surf = cv2.xfeatures2d.SURF_create(hessianThreshold=10, extended=extended)  # low (default 100), to fill large budgets

    def extract(self, rgb: np.ndarray) -> Features:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        # detect first and describe only the keypoints that are kept: the low threshold finds many more
        kps = sorted(self.surf.detect(gray, None), key=lambda k: -k.response)[:self.max_kpts]
        kps, d = self.surf.compute(gray, kps) if kps else ([], None)
        return _strongest(kps, np.zeros((0, self.dim), np.float32) if d is None else d, gray, self.max_kpts)


def _strongest(kps, desc, gray, n) -> Features:
    c = lambda f, m=(): np.array([f(k) for k in kps], np.float32).reshape(-1, *m)
    r = c(lambda k: k.response)
    i = np.argsort(-r, kind="stable")[:n]
    return Features(c(lambda k: k.pt, (2,))[i], desc[i].astype(np.float32), r[i], gray.shape[::-1], c(lambda k: k.size)[i], np.deg2rad(c(lambda k: k.angle))[i])


class DashExtractor:
    """DASH (the dashcv package). The low detection threshold lets it fill the keypoint budget; responses then rank the keypoints."""

    name = "dash"

    def __init__(self, max_kpts: int = 2048, threshold: float = 0.004, upright: bool = False, trained_3d: bool = False):
        from dashcv import DASH, DEFAULT_MODEL, MODEL_3D

        self.max_kpts = max_kpts
        self.name = "dash3d" if trained_3d else self.name + "_upright" if upright else self.name
        self.dash = DASH(max_kpts, model=MODEL_3D if trained_3d else DEFAULT_MODEL, pool=2 if trained_3d else 0, threshold=threshold,
                         threads=torch.get_num_threads(), upright=upright)

    def _pack(self, k, desc, gray) -> Features:
        h, w = gray.shape
        # scales follow OpenCV: size is a diameter, twice sigma
        return Features(k[:, :2].copy(), desc, k[:, 4].copy(), (w, h), 2 * k[:, 2], k[:, 3].copy())

    def extract(self, rgb: np.ndarray) -> Features:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        k, _, d = self.dash.detect_and_compute(gray)
        d = d.astype(np.float32)  # int8 rounding and clipping leave norms slightly below 1, so restore unit length
        return self._pack(k, d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-6), gray)


def sift_keypoints(k: np.ndarray, layers: int = 3, sigma0: float = 1.6):
    """(x, y, sigma, angle, response) rows to cv2.KeyPoint, with the octave and layer that OpenCV SIFT needs to pick its image."""
    out = []
    for x, y, s, a, r in k.tolist():
        level = int(np.clip(round(layers * np.log2(2 * s / sigma0)), 1, 10 * layers))  # OpenCV starts at twice the resolution
        octave, layer = (level - 1) // layers, (level - 1) % layers + 1
        out.append(cv2.KeyPoint(x, y, 2 * s, float(np.rad2deg(a)) % 360.0, r, ((octave - 1) & 255) | (layer << 8)))
    return out


class DashRootSiftExtractor(DashExtractor):
    """DASH detector with RootSIFT descriptors: isolates the detector, and works with the LightGlue weights trained for SIFT."""

    name = "dash_rootsift"

    def extract(self, rgb: np.ndarray) -> Features:
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        k, _ = self.dash.detect(gray)
        if len(k) == 0:
            return self._pack(k, np.zeros((0, 128), np.float32), gray)
        kept, d = cv2.SIFT_create().compute(gray, sift_keypoints(k))
        if len(kept) != len(k):
            raise RuntimeError("OpenCV dropped keypoints; descriptors would be misaligned")
        return self._pack(k, to_rootsift(d.astype(np.float32)), gray)


def _to_tensor(rgb: np.ndarray, pad_to: int = 1) -> torch.Tensor:
    h, w = rgb.shape[:2]
    H, W = -(-h // pad_to) * pad_to, -(-w // pad_to) * pad_to
    if (H, W) != (h, w):
        padded = np.zeros((H, W, 3), dtype=rgb.dtype)
        padded[:h, :w] = rgb
        rgb = padded
    return torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1)[None].float() / 255.0


class DiskExtractor:
    name = "disk"

    def __init__(self, max_kpts: int = 2048):
        from kornia.feature import DISK

        self.max_kpts = max_kpts
        self.model = DISK.from_pretrained("depth").eval()

    @torch.inference_mode()
    def extract(self, rgb: np.ndarray) -> Features:
        h, w = rgb.shape[:2]
        out = self.model(_to_tensor(rgb), n=self.max_kpts, pad_if_not_divisible=True)[0]
        return Features(
            out.keypoints.numpy().astype(np.float32),
            out.descriptors.numpy().astype(np.float32),
            out.detection_scores.numpy().astype(np.float32),
            (w, h),
        )


class AlikedExtractor:
    """ALIKED (kornia port). `model_name` picks the pretrained weights; `checkpoint` overrides them with fine-tuned ones."""

    def __init__(self, max_kpts: int = 2048, model_name: str = "aliked-n16", checkpoint=None, name: str = "aliked", detection_threshold: float = 0.2):
        from kornia.feature import ALIKED

        self.name = name
        self.max_kpts = max_kpts
        self.model = ALIKED.from_pretrained(model_name, detection_threshold=detection_threshold)
        if checkpoint is not None:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.model.load_state_dict(state["model"] if "model" in state else state)
        self.model.eval()

    @torch.inference_mode()
    def extract(self, rgb: np.ndarray) -> Features:
        h, w = rgb.shape[:2]
        out = self.model(_to_tensor(rgb, pad_to=32), image_size=torch.tensor([[w, h]]))[0]
        kp, desc, sc = out.keypoints, out.descriptors, out.keypoint_scores
        inside = (kp[:, 0] < w) & (kp[:, 1] < h) & (kp[:, 0] >= 0) & (kp[:, 1] >= 0)
        kp, desc, sc = kp[inside], desc[inside], sc[inside]
        order = sc.argsort(descending=True)[: self.max_kpts]
        return Features(
            kp[order].numpy().astype(np.float32),
            desc[order].numpy().astype(np.float32),
            sc[order].numpy().astype(np.float32),
            (w, h),
        )

    @torch.inference_mode()
    def describe_at(self, rgb: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
        """Descriptors of this model at given pixel positions (N, 2), with the detector bypassed. Used to test the descriptor
        on its own (ground-truth points) and to pair one model's detector with another model's descriptor."""
        if len(keypoints) == 0:
            return np.zeros((0, 128), np.float32)
        t = _to_tensor(rgb, pad_to=32)
        H, W = t.shape[-2:]
        fmap, _ = self.model.extract_dense_map(t)
        wh = torch.tensor([W - 1, H - 1], dtype=torch.float32)
        kn = torch.from_numpy(np.asarray(keypoints, np.float32)) / wh * 2.0 - 1.0  # same normalisation as ALIKED.forward
        desc, _ = self.model.desc_head(fmap, [kn])
        return desc[0].numpy().astype(np.float32)


class HybridAlikedExtractor:
    """Keypoints from one ALIKED-family model, descriptors from another at those keypoints. Separates what the detector and
    the descriptor each contribute: swap one half and keep the other."""

    def __init__(self, detector, descriptor, name: str):
        self.det, self.desc, self.name = detector, descriptor, name

    def extract(self, rgb: np.ndarray) -> Features:
        f = self.det.extract(rgb)
        return Features(f.keypoints, self.desc.describe_at(rgb, f.keypoints), f.scores, f.image_size)

    def describe_at(self, rgb: np.ndarray, keypoints: np.ndarray) -> np.ndarray:
        return self.desc.describe_at(rgb, keypoints)


PYRAMID = (1.0, 0.71, 0.5, 0.35, 0.25)


def pyramid_budget(max_kpts: int, levels=PYRAMID) -> list:
    """Keypoints per level, proportional to the level's area (a level has as much image as its area), at least 1 each."""
    area = np.array(levels, float) ** 2
    return [max(1, int(round(max_kpts * a / area.sum()))) for a in area]


class MultiScaleExtractor:
    """Runs a base extractor on an image pyramid (shrink factors `levels`) and pools the keypoints, mapped back to the full
    image. A learned detector only tolerates about 0.7x to 1.4x; with the pyramid, a region seen 2 to 4x larger in one image
    is also described at a matching size in the other. Descriptors stay those of the base model, so its matcher still applies."""

    def __init__(self, base, levels=PYRAMID, name: str = "ms"):
        self.base, self.levels, self.name = base, tuple(levels), name
        self.max_kpts = base.max_kpts

    def extract(self, rgb: np.ndarray) -> Features:
        h, w = rgb.shape[:2]
        kps, descs, scores = [], [], []
        saved = self.base.max_kpts
        try:
            for s, n in zip(self.levels, pyramid_budget(self.max_kpts, self.levels)):
                nw, nh = max(32, int(round(w * s))), max(32, int(round(h * s)))
                img = rgb if (nw, nh) == (w, h) else cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
                self.base.max_kpts = n
                f = self.base.extract(img)
                sx, sy = nw / w, nh / h
                kps.append((f.keypoints + 0.5) / [sx, sy] - 0.5)  # pixel centres: x' = (x + 0.5) * s - 0.5
                descs.append(f.descriptors)
                scores.append(f.scores)
        finally:
            self.base.max_kpts = saved
        return Features(np.concatenate(kps).astype(np.float32), np.concatenate(descs).astype(np.float32),
                        np.concatenate(scores).astype(np.float32), (w, h))


class KeyNetAffNetHardNetExtractor:
    """Learned affine-covariant pipeline: KeyNet detector, AffNet affine shape and OriNet orientation, HardNet descriptor."""

    name = "keynet"

    def __init__(self, max_kpts: int = 2048):
        from kornia.feature import KeyNetAffNetHardNet

        self.model = KeyNetAffNetHardNet(num_features=max_kpts, upright=False, device=torch.device("cpu")).eval()

    @torch.inference_mode()
    def extract(self, rgb: np.ndarray) -> Features:
        h, w = rgb.shape[:2]
        gray = _to_tensor(rgb).mean(dim=1, keepdim=True)
        lafs, resp, desc = self.model(gray)
        return Features(
            lafs[0, :, :, 2].numpy().astype(np.float32),  # LAF (local affine frame) centre
            desc[0].numpy().astype(np.float32),
            resp[0].numpy().astype(np.float32),
            (w, h),
        )


class DedodeExtractor:
    """DeDoDe: detector (L) and descriptor (B) trained separately, the 'decoupled' design."""

    name = "dedode"

    def __init__(self, max_kpts: int = 2048):
        from kornia.feature import DeDoDe

        self.max_kpts = max_kpts
        self.model = DeDoDe.from_pretrained(detector_weights="L-upright", descriptor_weights="B-upright").eval()

    @torch.inference_mode()
    def extract(self, rgb: np.ndarray) -> Features:
        h, w = rgb.shape[:2]
        kp, sc, desc = self.model(_to_tensor(rgb), n=self.max_kpts)
        # kornia reports pixel i at i + 0.5; every other extractor here uses integer pixel centres.
        return Features((kp[0] - 0.5).numpy().astype(np.float32), desc[0].numpy().astype(np.float32),
                        sc[0].numpy().astype(np.float32), (w, h))


def get_extractor(name: str, max_kpts: int = 2048):
    if name == "sift":
        return SiftExtractor(max_kpts, root=False)
    if name == "rootsift":
        return SiftExtractor(max_kpts, root=True)
    if name == "rootsift_upright":
        return SiftExtractor(max_kpts, root=True, upright=True)
    if name == "dspsift":
        return DspSiftExtractor(max_kpts)
    if name == "orb":
        return OrbExtractor(max_kpts)
    if name == "akaze":
        return AkazeExtractor(max_kpts)
    if name in ("surf", "surf128"):
        return SurfExtractor(max_kpts, extended=name == "surf128")
    if name == "dash":
        return DashExtractor(max_kpts)
    if name == "dash_upright":  # no orientation: assumes both photos are upright, as ALIKED does
        return DashExtractor(max_kpts, upright=True)
    if name == "dash3d":  # upright, with the projection and keypoint scorer trained on posed 3D pairs (dash_train.py)
        return DashExtractor(max_kpts, threshold=0.002, upright=True, trained_3d=True)
    if name == "aliked_low":  # low detection threshold, so that ALIKED can fill large keypoint budgets
        return AlikedExtractor(max_kpts, name=name, detection_threshold=0.01)
    if name == "dash_rootsift":
        return DashRootSiftExtractor(max_kpts)
    if name == "dash_rootsift_upright":
        return DashRootSiftExtractor(max_kpts, upright=True)
    if name == "disk":
        return DiskExtractor(max_kpts)
    if name == "aliked":
        return AlikedExtractor(max_kpts)
    if name == "aliked_rot":  # the ALIKED authors' rotation-augmented weights
        return AlikedExtractor(max_kpts, model_name="aliked-n16rot", name=name)
    if name.startswith("alikedzig_"):  # alikedzig_<preset>__<descriptor>: the Ziggurat detector (detector.py)
        from .detector import build

        return build(name, max_kpts)
    if name.startswith("alikedms_"):  # alikedms_<ALIKED-family name>: the same model on an image pyramid
        return MultiScaleExtractor(get_extractor(name[len("alikedms_"):], max_kpts), name=name)
    if name.startswith("alikedhyb_"):  # alikedhyb_<detector name>__<descriptor name>, both ALIKED-family names
        det, desc = name[len("alikedhyb_"):].split("__")
        return HybridAlikedExtractor(get_extractor(det, max_kpts), get_extractor(desc, max_kpts), name)
    if name.startswith("alikedft_"):  # our fine-tuned weights: $SSBENCH_CKPT_DIR/<tag>.pt, default ./checkpoints
        tag = name[len("alikedft_"):]
        return AlikedExtractor(max_kpts, checkpoint=Path(os.environ.get("SSBENCH_CKPT_DIR", "checkpoints")) / f"{tag}.pt", name=name)
    if name in ("xfeat", "xfeat_star"):  # the authors' code: see xfeat.py
        from .xfeat import XFeatExtractor

        return XFeatExtractor(max_kpts, dense=name == "xfeat_star")
    if name == "keynet":
        return KeyNetAffNetHardNetExtractor(max_kpts)
    if name == "dedode":
        return DedodeExtractor(max_kpts)
    raise ValueError(f"unknown extractor {name!r}")
