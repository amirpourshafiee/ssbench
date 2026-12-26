# dashcv

DASH finds the same points in two photos, without a neural network. It runs on a CPU in C++, or on a GPU, and needs nothing but NumPy.

```bash
pip install dashcv
```

```python
from dashcv import DashPairMatcher

points_a, points_b, info = DashPairMatcher(consistent=True).match(photo_a, photo_b)
```

The photos are grayscale NumPy arrays of 8-bit integers, from any image library. They may be turned by any angle.

| option | what it does |
|---|---|
| `consistent=True` | keeps matches that agree with their neighbours (AdaLAM filter) instead of a ratio test |
| `views=True` | handles strong changes of viewpoint, for 2 to 2.5 times the time |
| `fast=True` | about 20% less time on a CPU (30 to 45% on older ones), up to 1% fewer matches |
| `DashPairMatcher(16384)` | more keypoints than the usual 8192: more accurate, slower |
| `match(..., angle=0)` | for photos that are both upright: faster |
| `backend="gpu"` | runs on an NVIDIA or Apple GPU; needs PyTorch: `pip install "dashcv[gpu]"` |

For keypoints and descriptors of a single photo: `DASH(2048).detect_and_compute(photo)`.

## How good is it?

Relative camera pose on 17 ETH3D scenes that played no part in its design (AUC@5: area under the curve of pose errors up to 5 degrees, higher is better), on 2 CPU cores:

| | AUC@5 | time per pair |
|---|---|---|
| DASH, `views=True`, 16384 keypoints | 89.4 | 0.49 s |
| ALIKED (2048 keypoints) + LightGlue | 86.2 | 8.4 s |
| DASH | 84.9 | 0.21 s |
| DSP-SIFT (COLMAP) | 79.8 | 4.9 s |
| RootSIFT (OpenCV) | 77.5 | 0.67 s |

**This does not mean it is more accurate than ALIKED + LightGlue.** With 4096 or 8192 keypoints for ALIKED the two are level (88.5 and 89.4), on a GPU most of the speed lead is gone (on an A100 ALIKED + LightGlue is faster at equal accuracy), and on landmark photos DASH is slightly behind. Indoors, on
ScanNet, XFeat with LighterGlue is better. DASH also needs many keypoints: with 2048 it is worse than ALIKED. All results, including the bad ones:
[experiments](https://github.com/amirpourshafiee/dashcv/blob/main/docs/experiments.md).

## Where it runs

Ready-made packages for Python 3.10 to 3.14 on Linux (x86 and ARM) and Apple silicon Macs. Elsewhere pip compiles it, which needs a C++17 compiler. Without one, or on Windows (not
tested), set `DASHCV_NATIVE=0` before installing for the Python version, which is about 12 times slower.

[Source, benchmark and issues](https://github.com/amirpourshafiee/dashcv). MIT licence. Not related to Plotly's Dash.
