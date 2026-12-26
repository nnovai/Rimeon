# Rimeon 0.26 · experimental single-focus tracker

Read Rimeon-0.26.html in a browser. Linux x86-64, GCC, FP32. The original 23.pt classifier and 24.bin export are unchanged. This is a binary pedestrian presence experiment for fixed cameras. The IDs are local, temporary track numbers, not person identification. One process per stream.

```sh
sh build26.sh
g++ -std=c++17 -O2 test26.cpp -o test26 && ./test26
ffmpeg -loglevel error -i input.mp4 -vf scale=256:144:flags=area -pix_fmt bgr24 -f rawvideo - | ./tracker 24.bin > decisions.txt
```

Fields: binary presence, skipped CNN, compute microseconds, focus x y width height, CNN person probability (-1 on skip), track ID (0 for negative), consecutive unmatched updates (interpret only with active ID). Coordinates describe motion focus, not a calibrated pedestrian box. Negative frames can include a rejected candidate. An initial scene containing a person, camera motion, occlusion or changing light can break the background assumptions. Not for safety decisions.

The tracker estimates center velocity using a 0.35 update fraction, predicts a bounded next position, and matches nearby motion rectangles using center and size differences. It coasts for two frames, then tests an anchor against the first frame for up to 120 frames. Motion matches trigger a CNN check after 18 frames. Similar rejected boxes wait five frames before retrying. A geometric rule can override weak person scores. Memory, matching and heuristics changed together. No isolated causal effect or ID accuracy is claimed.

## Repeat on a copy

Report only: install numpy 2.3.5 and run python report26.py. For video, use Python 3.12, numpy 2.3.5, opencv-python-headless 4.12.0.88 (installed with --no-deps here), onnxruntime 1.32.0. See frames26.py for public video and weight URLs and sources26.txt for hashes. Allow 1 GB for local files. Raw videos and the third-party ONNX file are not bundled. Choose available CPU numbers. Measurements overwrite JSON files.

```sh
python frames26.py
python extra26.py
sh build26.sh
taskset -c 3 python bench26.py
taskset -c 1 python bench26.py rivals
taskset -c 1 python rivals26.py
python review26.py
python report26.py
```

retina/tracker JSON suffixes 0–2 denote repeat number. For rivals 0 and 1 are disjoint sets (clips 4–8 and 9–12). Labels in labels26.py and review25.py use local zero-based frame indices divisible by 8. Each segment resets model state. IDs 0–3 are previous videos. 4–8 use the first 320 frames of five other recordings. 9–12 start at frame 320 of 4–7 for another 160 frames. Output times exclude decoding, common resize to 256×144 BGR and I/O. OpenCV HOG people detection resizes to 512×288. Other rival heads reuse the 0.24 split-0 fit with 96×96 inputs. MobileNetV2 then resizes to 224×224. Competitor-specific resizes included. Peak RSS includes libraries. Measurements ran on a shared host and some jobs overlapped on separate cores. See the report for limitations.
