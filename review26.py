import json
from pathlib import Path
import numpy as np
from labels26 import names, label

old = range(4)
new = range(4, 9)
methods = {
    "retina": "Rimeon 0.25",
    "tracker": "Rimeon 0.26",
    "people": "OpenCV HOG + SVM",
    "HOG": "HOG + LR",
    "MobileNetV2": "MobileNetV2 + LR",
}


def load(k):
    if k not in ("retina", "tracker"):
        return [
            json.loads(Path(k + "-0.json").read_text())
            | json.loads(Path(k + "-1.json").read_text())
        ]
    return [
        json.loads(Path(f"{k}-{r}.json").read_text())
        for r in range(3 if k in ("retina", "tracker") else 1)
    ]


def metrics(runs, ids=new):
    pairs = []
    times = []
    rss = []
    for run in runs:
        times.append([u / 1000 for i in ids for u in run[str(i)]["us"]])
        for i in ids:
            a = run[str(i)]
            assert a["pred"] == runs[0][str(i)]["pred"]
            rss.append(a["kib"] / 1024)
    for i in ids:
        a = runs[0][str(i)]
        for j, y in enumerate(a["pred"]):
            if j % 8 == 0 and label(i, j) >= 0:
                pairs.append((label(i, j), y))
    tp, fn, fp, tn = [pairs.count(t) for t in [(1, 1), (1, 0), (0, 1), (0, 0)]]
    return dict(
        tp=tp,
        fn=fn,
        fp=fp,
        tn=tn,
        rec=100 * tp / max(1, tp + fn),
        prec=100 * tp / max(1, tp + fp),
        acc=100 * (tp + tn) / len(pairs),
        avg=np.mean(times),
        p95=np.percentile(times, 95),
        ram=max(rss),
        calls=sum(runs[0][str(i)]["calls"] for i in ids),
        reps=np.mean(times, axis=1).tolist(),
    )


extra = range(9, 13)
allnew = range(4, 13)
if __name__ == "__main__":
    for k in methods:
        if not Path(k + "-1.json").exists():
            continue
        runs = load(k)
        for ids in (
            [old, new, extra, allnew, range(13)]
            if k in ("retina", "tracker")
            else [new, extra, allnew]
        ):
            print(
                k,
                ids,
                *(
                    round(v, 3) if not isinstance(v, list) else np.round(v, 3)
                    for v in metrics(runs, ids).values()
                ),
            )
