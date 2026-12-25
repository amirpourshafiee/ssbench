"""COLMAP's DSP-SIFT in a process of its own.

Importing pycolmap next to PyTorch aborts Python on Apple silicon (seen on GitHub's Mac), probably because each brings its own threading library.
This module must therefore not import torch, nor anything that does.
"""
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

_sift = None


def _start(max_kpts):
    global _sift
    import pycolmap

    o = pycolmap.FeatureExtractionOptions()
    o.sift.max_num_features, o.sift.domain_size_pooling, o.num_threads = max_kpts, True, 1
    _sift = pycolmap.Sift(o, pycolmap.Device.cpu)


def _extract(gray):
    return _sift.extract(gray)


class DspSift:
    def __init__(self, max_kpts):
        self.pool = ProcessPoolExecutor(1, multiprocessing.get_context("spawn"), _start, (max_kpts,))

    def extract(self, gray):
        """uint8 photo -> (keypoints [n x 4: x, y, scale, angle], descriptors [n x 128])"""
        return self.pool.submit(_extract, gray).result()
