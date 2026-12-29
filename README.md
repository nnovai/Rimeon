# Rimeon Vision

**Offline image classification on a CPU with a 373,496-byte model.** Rimeon 0.32 chooses a primary label and independently reports whether a person, car or bicycle is present. Each class has a 7×7 attention map. The C++17 runtime works without a GPU, PyTorch or a network connection.

[Turkish guide](README.tr.md) · [Training](START32.md) · [Benchmark](RAPOR32.md) · [Results JSON](results32.json) · [MIT license](LICENSE)

## Try 0.32

On Linux with Python 3.12, venv and g++, run the following from a terminal.

```sh
git clone https://github.com/nnovai/Rimeon-Vision.git
cd Rimeon-Vision
python3 -m venv .venv
. .venv/bin/activate
python -m pip install numpy opencv-python-headless
python weights32.py
sh build32.sh
python infer32.py park.png walker.png car.png bike.png
python test32.py
```

The weights script reconstructs 32.bin from the tracked text checkpoint and verifies its SHA-256 digest. To inspect the grids, run `python infer32.py --maps walker.png` or open [Retina32.html](Retina32.html) locally. The viewer contains four recorded examples. A peak indicates a region of interest and does not establish that an object is present.

## What changed

| VOC 2007 measure | 0.31 | 0.32 |
|---|---:|---:|
| Primary label correct, 876 images | 745 | 777 (88.70%) |
| False person alarms, 588 negatives | 9 | 16 |
| Multi-label macro F1, 4,784 images | 73.05% | 77.43% |
| Median CPU time per prepared frame | 8.34 ms | 2.53 ms |

These project measurements used a single CPU stream on a Ryzen 7 2700X. Timings exclude JPEG decoding and resizing. The 876-image benchmark is a subset of the larger evaluation. Model size refers to the weights and thresholds on disk. Peak process memory was 7,872 KiB.

Rimeon builds on an ImageNet-pretrained ShuffleNet V2 x0.5 backbone. Version 0.32 trained the final convolution, attention layer and classification heads on 15,806 VOC images. The [native implementation](photo32.cpp) has AVX2/FMA and portable paths. Contributions comparing these paths on other CPUs are welcome. Please include compiler flags, CPU model and any prediction differences.

## Earlier versions

## 0.31 · [Training and inference](START31.md) · [VOC report](RAPOR31.md)

ImageNet-initialized ShuffleNet V2 x0.5, fine-tuned end to end. Single-label and multi-label classification in one 372,896-byte file. Run sh build31.sh and python3 infer31.py walker.png after running python3 weights31.py.

## 0.30 · Experimental multi-label retina

[Build and run](START30.md) · [VOC 2007 results](RAPOR30.md) · [Raw metrics](results30.json)

Frozen 0.29 encoder with independently trained person, car and bicycle heads. Use legacy mode for single-label classification.

## 0.29 · [Retina V2](START29.md)

Compare automatic zoom, the attention map and uniform pooling. The 468,740-byte model made fewer false person predictions but missed more people than 0.28. [0.29 · TR](Rimeon-0.29.html)

## 0.28 · [Learned spatial attention](START28.md)

Compare both CPU classifiers and see the focus map. The new model uses 20,000 training photos and fits in 468,188 bytes. [0.28 · TR](Rimeon-0.28.html)

## 0.27 · [Photo training](START27.md)

The updated CNN uses 3,937 source photos. Compare both versions in the offline image lab. [Report in Turkish](Rimeon-0.27.html)

## 0.26.1 · [Offline photo test](LAB.md)

Compare the original fast classifier with a two-model mode on the same photo. See build instructions, measured latency and limitations.

## 0.26

[Build and tests](START26.md) · [Turkish report](Rimeon-0.26.html)

The tracker predicts where one moving region will appear next and briefly remembers it when motion stops. On the held-out segment it found 51 of 66 positive frames and raised 3 false alarms in 9 negative frames. This benchmark measures presence, not identity or box accuracy.

## 0.25

[Build and tests](START25.md) · [Turkish report](Rimeon-0.25.html)

The C++ retina selects moving regions in a fixed camera stream. It found pedestrians in 11 of 13 positive frames in the final segment, with 3 false alarms in 26 negative frames.

## 0.24

Experimental C++ runtime · [Build and measurements](BENCH24.md) · [HTML report in Turkish](Rimeon-0.24.html)

Same 171/194 photo decisions correct as 0.23. Memory skipped 110/384 calls without changing labels. Only 15/45 manually reviewed video frames were correct. This is a whole-image classifier, unsuitable for pedestrian detection.

[Türkçe](README.tr.md) · [Test suite](test_rimeon.py) · [Benchmark protocol](BENCHMARK.md) · [HTML report](Rimeon-0.23.html)

**Rimeon** assigns one label to an image on the CPU. Its four classes are background, person, car and bicycle. The repository includes two trained checkpoints, a small demo and raw measurements from 194 held-out web photos.

## Try 0.23 locally

Tested on Linux with Python 3.12. No GPU or training data required.

```bash
git clone https://github.com/nnovai/Rimeon-Vision.git
cd Rimeon-Vision
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python infer.py park.png walker.png car.png bike.png
```

| ![Park](park.png) | ![Walker](walker.png) | ![Car](car.png) | ![Bike](bike.png) |
|:---:|:---:|:---:|:---:|
| Background | Person | Car | Bicycle |
| 95.93% | 99.79% | 89.48% | 99.97% |

These are 0.23 softmax scores on four AI-generated scenes. They demonstrate the command and are excluded from the photo benchmark. Scores are uncalibrated.

Run `python infer.py path/to/photo.jpg` with your own image. The CLI prints the Turkish label and scores in this order — arka plan, insan, araba, bisiklet.

## What changed in 0.23?

We added 257 photos, including 80 bicycles and 92 backgrounds, then fine-tuned 0.22 for eight epochs. The architecture stayed fixed. Both versions use the same 194 test photos below.

| Metric | 0.22 | 0.23 |
|---|---:|---:|
| Correct | 152 / 194 | **171 / 194** |
| Accuracy | 78.35% | **88.14%** |
| Median inference | 2.218 ms | 2.171 ms |
| P95 inference | 4.915 ms | 4.902 ms |
| Peak process RSS | 293.25 MiB | 293.26 MiB |

![Recall by class for both checkpoints](recall.png)

**Where it fails.** Of 40 person images, 0.23 mislabeled five as bicycles, two as cars and two as background. Seven of 51 backgrounds were called bicycles. Person recall fell by 2.5 percentage points. We missed our overall 90% target.

The timings cover preprocessed tensors on one Xeon core. Small timing differences may reflect system noise. No phone, Raspberry Pi or live video measurements are included.

## Model and tests

OpenCV resizes to 96 × 96 BGR. Four convolution blocks use 16, 32, 48 and 64 channels. The network pools to 2 × 2 and maps 256 features to four logits. We average logits for the original and its mirror before softmax. The model always selects one class, even for unfamiliar subjects. It cannot locate or track individual objects.

```bash
python -m unittest -v
python report.py
```

The tests check split counts and duplicate hashes, reconstruct both confusion matrices, and run both models on the examples. Open the resulting Rimeon-0.23.html locally. [Benchmark notes](BENCHMARK.md) explain which results can be reproduced without the source photos.

## Contributing

For model changes, report per-class errors, input resolution, CPU and thread count. Keep validation and test images separate. The next priority is distinguishing pedestrians from bicycles on unseen street scenes.
