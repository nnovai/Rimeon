import cv2 as cv, hashlib, numpy as np, urllib.request
from pathlib import Path
from frames25 import files

new = [
    "one-by-one-person-detection.mp4",
    "store-aisle-detection.mp4",
    "worker-zone-detection.mp4",
    "face-demographics-walking-and-pause.mp4",
    "road.avi",
]


def get(p):
    urls = {
        "road.avi": "https://raw.githubusercontent.com/andrewssobral/simple_vehicle_counting/master/dataset/video.avi",
        "vtest.avi": "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/vtest.avi",
        "mobile.onnx": "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx",
    }
    if not Path(p).exists():
        urllib.request.urlretrieve(
            urls.get(
                p,
                "https://raw.githubusercontent.com/intel-iot-devkit/sample-videos/master/"
                + p,
            ),
            p,
        )
    assert (
        hashlib.sha256(Path(p).read_bytes()).hexdigest()
        == dict(x.split() for x in Path("sources26.txt").read_text().splitlines())[p]
    )


if __name__ == "__main__":
    get("mobile.onnx")
    for i, p in enumerate(files + new):
        get(p)
        cap = cv.VideoCapture(p)
        with open(f"v{i}.raw", "wb") as f:
            for j in range(368 if i < 4 else 320):
                ok, a = cap.read()
                if not ok:
                    raise ValueError((p, j))
                cv.resize(a, (256, 144), interpolation=cv.INTER_AREA).tofile(f)
        cap.release()
