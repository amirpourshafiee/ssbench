"""OpenCV, loaded only where it is needed. DASH's C++ version runs without it; viewpoint correction and the Python version do not.

It is not a dependency of the pip package on purpose: opencv-python and opencv-python-headless overwrite each other's files, so installing one
into a project that uses the other would break it.
"""
try:
    import cv2
except ImportError:

    class _Missing:
        def __getattr__(self, name):
            raise ImportError("this part of DASH needs OpenCV: pip install opencv-python-headless (or opencv-python, if the project shows windows)")

    cv2 = _Missing()
