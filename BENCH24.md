# Rimeon 0.24 • experimental CPU runtime

The network is still 23.pt. Batch normalization is folded into convolution. The FP32 engine uses channel-last storage, six-column blocks and the same two-view flip average. No retraining of Rimeon. Linux x86-64 build used here (GCC, AVX-512 capable host).

```sh
g++ -std=c++17 -O3 -march=native -ffast-math -mprefer-vector-width=512 rimeon.cpp -o rimeon
python test24.py
ffmpeg -loglevel error -i input.mp4 -vf scale=96:96:flags=area -pix_fmt bgr24 -f rawvideo - | ./rimeon 24.bin --memory
```

Omit the vector width flag on other architectures. Output columns are class ID, reuse flag, compute microseconds, then probabilities for background, person, car and bicycle in order. Omit --memory for independent images. Restart for each camera. One process handles one stream. Use trusted local weights only.

Reuse requires a previous top probability of at least 0.80, mean absolute byte difference at most 2 globally and 12 in every 8×8 tile relative to the last evaluated frame. After five reuses the next frame is always evaluated. Small changes can still be missed and a confident mistake can persist.

| Method | Photos | Video sample | Mean ms | Median ms | P95 ms | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| PyTorch 0.23 |171/194|15/45|4.668|3.793|10.530|259.05|
| C++ |171/194|15/45|3.398|2.463|5.876|2.65|
| C++ memory |171/194|15/45|1.994|1.923|5.250|2.64|
| HOG + logistic |150/194|17/45|0.290|0.159|1.110|44.22|
| MobileNetV2 + logistic |188/194|14/45|17.815|15.520|25.740|106.10|

Timing and memory cover video only. One serial pass per method per clip on Xeon Platinum 8573C, Linux CPU 1, one thread, fresh processes, first inference included. Time includes feature extraction, decision and memory checks, excludes file I/O, loading, decoding and shared resize. RSS is the maximum Linux VmHWM including runtime libraries. Shared CPU noise and cold calls affect means. These ratios are not device or energy benchmarks.

384 frames agreed with 0.23 even with 110 reuses. Without reuse the largest absolute probability difference across 578 inputs was about 8e-7 at printed precision. Agreement is not accuracy. Only 2/28 person and 0/4 car samples were correct, versus 13/13 background. No bicycle sample in the reviewed frames. Whole-frame classification struggles with small subjects. Do not use for safety decisions.

## Repeat

Use a fresh environment for 0.24. OpenCV 4 exposes the HOG API used here. Run from the repository root after building above.

```sh
pip install numpy==2.3.5 joblib==1.5.3 scikit-learn==1.8.0 onnxruntime==1.32.0
pip install --no-deps opencv-python-headless==4.12.0.88
pip install torch==2.16.0+cpu --index-url https://download.pytorch.org/whl/cpu
python export24.py
python prepare24.py --video-only
taskset -c 1 python bench24.py --video-only
python review24.py
python report24.py
```

Choose an available CPU. The runner writes rerun24.json. Review and report use the published results24.json. To compare new video results use the clip keys in rerun24.json. The two included .npz files contain logistic heads fitted on split 0 (855 images). MobileNetV2 uses frozen ImageNet ONNX output features after enlarging the common 96×96 input to 224. HOG uses 9 bins and 8-pixel cells. The original photos are not bundled, see BENCHMARK.md. Omit both video-only flags only with the original photos to refit and rerun split 3. No new photo holdout was collected.

[ Intel sample videos ](https://github.com/intel-iot-devkit/sample-videos), [OpenCV vtest](https://github.com/opencv/opencv/tree/master/samples/data), [ONNX MobileNet](https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet). Download URLs in prepare24.py, SHA256 in sources24.txt. Each clip starts at frame zero and runs for 96 frames. One reviewer inspected every eighth frame, excluding three edge fragments. See review24.py for labels. This small, correlated, non-blinded sample is exploratory.
