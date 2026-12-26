"""Run from repo root. Original images must match data.json."""

from pathlib import Path
import cv2 as cv, numpy as np, json, hashlib, urllib.request


def features(kind):
    if kind == "HOG":
        hog = cv.HOGDescriptor((96, 96), (16, 16), (8, 8), (8, 8), 9)
        return lambda a: hog.compute(a).ravel()
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    net = ort.InferenceSession("mobile.onnx", opts, providers=["CPUExecutionProvider"])
    key = net.get_inputs()[0].name

    def extract(a):
        x = cv.resize(a, (224, 224))[:, :, ::-1].astype("f") / 255
        x = (x - np.float32([0.485, 0.456, 0.406])) / np.float32([0.229, 0.224, 0.225])
        return net.run(None, {key: x.transpose(2, 0, 1)[None]})[0].ravel()

    return extract


if __name__ == "__main__":
    import sys
    from sklearn.linear_model import LogisticRegression

    cv.setNumThreads(1)

    def fetch(name, url):
        if not Path(name).exists():
            urllib.request.urlretrieve(url, name)
        digest = hashlib.sha256(Path(name).read_bytes()).hexdigest()
        if (
            dict(
                line.split() for line in Path("sources24.txt").read_text().splitlines()
            )[name]
            != digest
        ):
            raise ValueError(name)

    fetch(
        "mobile.onnx",
        "https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx",
    )
    for i, name in enumerate(
        [
            "car-detection.mp4",
            "people-detection.mp4",
            "person-bicycle-car-detection.mp4",
            "vtest.avi",
        ]
    ):
        fetch(
            name,
            "https://raw.githubusercontent.com/"
            + (
                "intel-iot-devkit/sample-videos/master/"
                if i < 3
                else "opencv/opencv/master/samples/data/"
            )
            + name,
        )
        cap = cv.VideoCapture(name)
        with open(f"clip{i}.raw", "wb") as f:
            for j in range(96):
                ok, a = cap.read()
                assert ok
                cv.resize(a, (96, 96), interpolation=cv.INTER_AREA).tofile(f)
        cap.release()
    if "--video-only" in sys.argv:
        sys.exit(0)
    for k in [3, 0]:
        X, Y = [], []
        for p, h, y, t in json.load(open("data.json")):
            if t != k:
                continue
            path = Path("..") / p
            assert hashlib.sha256(path.read_bytes()).hexdigest() == h
            X.append(
                cv.resize(cv.imread(str(path)), (96, 96), interpolation=cv.INTER_AREA)
            )
            Y.append(y)
        if k == 3:
            np.array(X).tofile("photo.raw")
    for kind in ["HOG", "MobileNetV2"]:
        fn = features(kind)
        clf = LogisticRegression(max_iter=2000).fit(np.stack(list(map(fn, X))), Y)
        np.savez(kind + ".npz", w=clf.coef_, b=clf.intercept_)
