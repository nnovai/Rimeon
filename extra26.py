from frames26 import *

if __name__ == "__main__":
    for i, p in enumerate(new[:4]):
        get(p)
        cap = cv.VideoCapture(p)
        cap.set(cv.CAP_PROP_POS_FRAMES, 320)
        with open(f"v{i+9}.raw", "wb") as f:
            for j in range(160):
                ok, a = cap.read()
                assert ok
                cv.resize(a, (256, 144), interpolation=cv.INTER_AREA).tofile(f)
        cap.release()
