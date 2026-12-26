import cv2 as cv, numpy as np
from pathlib import Path

cv.setNumThreads(1)
files = [
    "car-detection.mp4",
    "people-detection.mp4",
    "person-bicycle-car-detection.mp4",
    "vtest.avi",
]
if __name__ == "__main__":
    for i, p in enumerate(files):
        cap = cv.VideoCapture(p)
        with open(f"v{i}.raw", "wb") as f:
            for j in range(368):
                ok, a = cap.read()
                assert ok
                cv.resize(a, (256, 144), interpolation=cv.INTER_AREA).tofile(f)
        cap.release()
