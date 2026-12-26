"""Linux. Run after prepare24.py, export24.py and compiling rimeon."""

import os, sys, time, json, subprocess

for key in ["OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"]:
    os.environ[key] = "1"
import numpy as np
from pathlib import Path


def worker(kind):
    if kind == "torch23":
        from core import load, predict, tensor, torch

        torch.set_num_threads(1)
        m = load("23")
        fn = lambda a: predict(m, tensor([a]))[0]
    else:
        from prepare24 import features, cv

        cv.setNumThreads(1)
        extract = features(kind)
        params = np.load(kind + ".npz")
        w, b = params["w"], params["b"]
        fn = lambda a: w @ extract(a) + b
    while data := sys.stdin.buffer.read(27648):
        a = np.frombuffer(data, "u1").reshape(96, 96, 3)
        start = time.perf_counter_ns()
        s = fn(a)
        label = int(s.argmax())
        print(label, 0, (time.perf_counter_ns() - start) / 1000, *s)
    print(
        next(l for l in open("/proc/self/status") if l.startswith("VmHWM")),
        file=sys.stderr,
    )


def run(kind, name):
    cmd = (
        ["./rimeon", "24.bin"] + (["--memory"] if kind == "memory" else [])
        if kind in ("native", "memory")
        else [sys.executable, __file__, kind]
    )
    with open(name + ".raw", "rb") as src:
        p = subprocess.run(cmd, stdin=src, capture_output=True, text=True, check=True)
    rows = np.array([list(map(float, l.split())) for l in p.stdout.splitlines()])
    assert rows.shape == (194 if name == "photo" else 96, 7)
    return (
        dict(
            kib=int(p.stderr.split("VmHWM:")[-1].split()[0]),
            labels=rows[:, 0].astype(int).tolist(),
            hits=int(rows[:, 1].sum()),
            us=rows[:, 2].tolist(),
        ),
        rows[:, 3:],
    )


video_only = "--video-only" in sys.argv
if len(sys.argv) > 1 and not video_only:
    worker(sys.argv[1])
else:
    out = {}
    for name in ["photo", "clip0", "clip1", "clip2", "clip3"]:
        if name == "photo" and video_only:
            continue
        result = out[name] = {}
        for kind in ["torch23", "native", "memory", "HOG", "MobileNetV2"]:
            d, s = run(kind, name)
            if kind == "torch23":
                ref = s
            if kind == "native":
                d["max_error"] = float(abs(ref - s).max())
                assert np.array_equal(ref.argmax(1), s.argmax(1))
            result[kind] = d
            print(name, kind, d["hits"], round(np.mean(d["us"])), d["kib"], flush=True)
        Path("rerun24.json").write_text(json.dumps(out))
