import os, subprocess, sys, json
from pathlib import Path
import numpy as np, cv2

cv2.setNumThreads(1)


def measure(kind):
    out = []
    for i in range(4):
        retina = kind == "retina"
        src = Path(f"v{i}.raw")
        if not retina:
            a = np.memmap(src, mode="r", dtype="u1").reshape(-1, 144, 256, 3)
            src = Path(f"small{i}.raw")
            np.stack(
                [cv2.resize(f, (96, 96), interpolation=cv2.INTER_AREA) for f in a]
            ).tofile(src)
        cmd = {
            "retina": ["./retina", "24.bin"],
            "memory": ["./rimeon", "24.bin", "--memory"],
        }.get(kind, [sys.executable, "bench24.py", kind])
        with src.open("rb") as f:
            p = subprocess.run(cmd, stdin=f, capture_output=True, text=True, check=True)
        rows = [list(map(float, r.split())) for r in p.stdout.splitlines()]
        assert len(rows) == 368
        out.append(
            dict(
                kib=int(p.stderr.split("VmHWM:")[-1].split()[0]),
                pred=[int(r[0] == 1) for r in rows],
                us=[r[2] for r in rows],
                boxes=[r[3:] for r in rows] if retina else [],
            )
        )
    Path(kind + "25.json").write_text(json.dumps(out))


if __name__ == "__main__":
    for k in sys.argv[1:] or ["memory", "HOG", "MobileNetV2", "retina"]:
        measure(k)
