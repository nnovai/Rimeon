import json, statistics as st
from pathlib import Path

data = json.loads(Path("results24.json").read_text())
photos = [r[2] for r in json.loads(Path("data.json").read_text()) if r[3] == 3]
# Frame 0,8,...,88. '-' means edge sliver, excluded.
keys = ["000000--2222", "000111111100", "00-111111111", "111111111111"]
clips = [data[f"clip{i}"] for i in range(4)]


def correct(a, b):
    return sum(x == y for x, y in zip(a, b))


truth = [int(x) for s in keys for x in s if x != "-"]


def stats(k):
    items = [r[k] for r in clips]
    us = [v for d in items for v in d["us"]]
    pred = [
        d["labels"][8 * j]
        for d, s in zip(items, keys)
        for j, x in enumerate(s)
        if x != "-"
    ]
    ref = [x for r in clips for x in r["native"]["labels"]]
    labels = [x for d in items for x in d["labels"]]
    return [
        correct(data["photo"][k]["labels"], photos),
        correct(pred, truth),
        st.mean(us) / 1000,
        st.median(us) / 1000,
        sorted(us)[364] / 1000,
        max(d["kib"] for d in items) / 1024,
        sum(d["hits"] for d in items),
        384 - correct(labels, ref),
        [sum(y == p == c for y, p in zip(truth, pred)) for c in range(3)],
    ]


if __name__ == "__main__":
    for k in data["photo"]:
        print(k, stats(k))
    print([truth.count(i) for i in range(3)])
    print([r["memory"]["hits"] for r in clips])
