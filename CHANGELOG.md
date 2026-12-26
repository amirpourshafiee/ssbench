# Changes to dashcv

## Unreleased

- `fast=True` in `DashPairMatcher`, `DASH` and `match`: about 20% less time per pair on a CPU, and 30 to 45% less on processors without 8-bit dot products, for up to 1% fewer matches. Off by default. Without it nothing changes.

## 0.1.0

First release: the DASH feature and `DashPairMatcher`, in C++ with a Python fallback, and on NVIDIA and Apple GPUs through PyTorch.
