"""Run from the source directory with CPU affinity set via taskset."""

import os, time, subprocess, json, sys
from pathlib import Path

for key in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[key] = "1"
import numpy as np


def worker(kind):
    import cv2 as cv

    cv.setNumThreads(1)
    if kind == "people":
        hog = cv.HOGDescriptor()
        hog.setSVMDetector(cv.HOGDescriptor_getDefaultPeopleDetector())

        def fn(x):
            boxes, _ = hog.detectMultiScale(
                cv.resize(x, (512, 288)), winStride=(8, 8), padding=(8, 8), scale=1.10
            )
            return len(boxes) > 0

    else:
        from prepare24 import features

        extract = features(kind)
        params = np.load(kind + ".npz")
        w, b = params["w"], params["b"]

        def fn(x):
            return (
                w @ extract(cv.resize(x, (96, 96), interpolation=cv.INTER_AREA)) + b
            ).argmax() == 1

    while data := sys.stdin.buffer.read(256 * 144 * 3):
        x = np.frombuffer(data, "u1").reshape(144, 256, 3)
        t = time.perf_counter_ns()
        label = int(fn(x))
        print(label, 0, (time.perf_counter_ns() - t) / 1000)
    print(
        next(l for l in open("/proc/self/status") if l.startswith("VmHWM")),
        file=sys.stderr,
    )


def measure(k, i):
    cmd = (
        [f"./{k}", "24.bin"]
        if k in ["retina", "tracker", "plain"]
        else [sys.executable, __file__, "worker", k]
    )
    with open(f"v{i}.raw", "rb") as f:
        p = subprocess.run(cmd, stdin=f, capture_output=True, text=True, check=True)
    rows = [list(map(float, r.split())) for r in p.stdout.splitlines()]
    assert len(rows) == (368 if i < 4 else 320 if i < 9 else 160)
    return dict(
        kib=int(p.stderr.split("VmHWM:")[-1].split()[0]),
        pred=[int(r[0]) for r in rows],
        us=[r[2] for r in rows],
        calls=sum(r[1] == 0 for r in rows),
        focus=[r[3:] for r in rows if len(r) > 3],
    )


def record(k, ids, repeat):
    path = Path(f"{k}-{repeat}.json")
    data = {i: measure(k, i) for i in ids}
    path.write_text(json.dumps(data, separators=(",", ":")))
    print(
        path, round(np.mean([u for d in data.values() for u in d["us"]]), 1), flush=True
    )


if __name__ == "__main__":
    if sys.argv[1:2] == ["worker"]:
        worker(sys.argv[2])
    elif sys.argv[1:2] == ["rivals"]:
        for k in ["HOG", "people", "MobileNetV2"]:
            record(k, range(4, 9), 0)
    else:
        for rep in range(3):
            for k in (["retina", "tracker"] if rep != 1 else ["tracker", "retina"]):
                record(k, range(13), rep)
