# Rimeon 0.25 • experimental fixed-camera pedestrian presence

Read Rimeon-0.25.html for results. This build adds a motion and shape heuristic to 24.bin. No retraining or identity tracking. One stream per process. Build on x86 Linux with GCC.

```sh
g++ -std=c++17 -O3 -march=native -ffast-math -mprefer-vector-width=512 retina.cpp -o retina
ffmpeg -loglevel error -i input.mp4 -vf scale=256:144:flags=area -pix_fmt bgr24 -f rawvideo - | ./retina 24.bin > decisions.txt
```

Columns are binary prediction, skipped CNN flag, compute microseconds, focus x/y/width/height and current crop person score (-1 if skipped). Focus may be retained from a previous positive decision or be an unconfirmed candidate. The score can refer to another crop during retention. Do not use as calibrated confidence or as a safety system.

## Repeat the benchmark

Use the Python environment from BENCH24.md. Run on a copy because benchmark files are replaced. The public videos and pretrained MobileNet weights are downloaded separately, verified against sources24.txt. Allow about 350 MB of scratch space. The compiler vector width flag is for x86. Choose an available CPU with CPU=1.

```sh
python prepare24.py --video-only
python frames25.py
sh run25.sh
python review25.py
python report25.py
```

To regenerate just the report from bundled JSON files, run python report25.py with NumPy installed. The first 288 frames per camera were used in development. Frames 288–367 use frozen settings on the same streams. The time per frame excludes initial resizing and decoding. Labels and exclusions are defined by truth() in review25.py. Slots without positive predictions have precision displayed as zero by convention.
