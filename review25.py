import json, numpy as np
from pathlib import Path


# Binary reference. -1 marks edge fragments.
def truth(i, j):
    if (i, j) in [(0, 48), (0, 56), (1, 16), (2, 16), (2, 88), (1, 336)]:
        return -1
    return int(
        i == 3
        or (i == 1 and (j >= 344 or 24 <= j <= 72 or 184 <= j <= 248))
        or (i == 2 and 24 <= j <= 80)
    )


def metrics(k, start=0, end=368):
    data = json.loads(Path(k + "25.json").read_text())
    pairs = [
        (truth(i, j), d["pred"][j])
        for i, d in enumerate(data)
        for j in range(start, end, 8)
        if truth(i, j) >= 0
    ]
    tp, fn, fp, tn = [pairs.count(t) for t in [(1, 1), (1, 0), (0, 1), (0, 0)]]
    ms = np.array([d["us"][start:end] for d in data]) / 1000
    return [
        tp,
        fn,
        fp,
        tn,
        100 * tp / (tp + fn),
        100 * tp / max(1, tp + fp),
        100 * (tp + tn) / len(pairs),
        ms.mean(),
        np.median(ms),
        np.percentile(ms, 95),
        max(d["kib"] for d in data) / 1024,
    ]


methods = ["memory", "retina", "HOG", "MobileNetV2"]
if __name__ == "__main__":
    for k in methods:
        if Path(k + "25.json").exists():
            print(k, *np.round(metrics(k), 3))
            if k == "retina":
                for i, d in enumerate(json.load(open(k + "25.json"))):
                    print(
                        i,
                        [
                            (j, b[:4], round(b[4], 2))
                            for j, b in enumerate(d["boxes"])
                            if j % 8 == 0
                            and truth(i, j) >= 0
                            and d["pred"][j] != truth(i, j)
                        ][:10],
                    )
