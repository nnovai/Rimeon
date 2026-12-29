# Rimeon Vision 0.28

[Interactive report in Turkish](Rimeon-0.28.html)

The single-pass photo CNN uses 20,000 training images, a learned spatial weight
map and 468,188 bytes of FP32 weights including the header (467,928 in 0.27).
The offline demo includes two models, examples, code and a WebAssembly runtime
and is therefore larger. The video engine and MobileNetV2 are not part of this test.

## Quick start

From the repository root, install Python 3 and NumPy 2.x. Use a scratch checkout
for re-training or re-measuring since the scripts overwrite their own outputs.

```sh
python weights27.py
python weights28.py
python test28.py
python report28.py
g++ -O3 -march=native -ffast-math -std=c++17 photo28.cpp -o photo28
./photo28 28.bin < frames.raw
```

Input is headerless, interleaved 96 × 96 BGR bytes. Each output row has the top
class, zero-based peak cell in row-major order, microseconds, then four scores
(background, person, car, bicycle). Cell -1 means no focus output. Pass 27.bin
to run the previous model or use `./photo28 28.bin --uniform` for the ablation.

For the offline demo, install ImageMagick with `convert`, then run the following.
The two models are evaluated on the same pixels. The optional display layer
never modifies the input. Browser time is separate from native CPU time.

```sh
python -m pip install ziglang==0.17.1 playwright
python lab28.py Rimeon-Vision-Test-0.28.html
python -m playwright install chromium
python smoke28.py Rimeon-Vision-Test-0.28.html
```

## Reproduce the main test without training photos

Obtain the public VOC 2007 test archive, install OpenCV and use the quick start
to reconstruct both binary checkpoints. The replay checks source digests, all
876 predictions for each mode and the peak location for each 0.28 prediction.
Other compilers or image decoders may differ at near-ties.

```sh
mkdir -p ../data27
curl -fL https://data.brainchip.com/dataset-mirror/voc/VOCtest_06-Nov-2007.tar -o ../data27/voc07test.tar
python verify28.py
```

## What changed

- Feature extraction through convolution six is frozen from 0.27. We cached
  FP16 feature maps for efficiency during training only. The last two
  convolutions, four-way head and a 65-parameter spatial head are optimized
  together for seven epochs. No teacher or external model supplies predictions.
- Layer seven has 64 channels on a 6 × 6 grid. A learned linear projection
  produces a scalar per cell. A squared clipped transform followed by mean
  normalization supplies 50 percent of the gain. The remaining half is uniform.
  These gains weight layer eight before pooling and classification. This is
  soft attention, so all 36 cells are still computed. The peak is a point,
  not a bounding box. A single label is returned, even for complex scenes.
- During training a soft target from annotated boxes supervises attention.
  Unannotated positive examples and additional crop views use classification
  loss only. As in 0.27, rows are unique source photos. Every epoch uses all
  20,000 full frames and 5,398 extra mirrored crop views. The 410 validation
  photos are separate. The checkpoint minimizes a weighted validation loss
  over 378 full frames (55%), their 378 crops (30%) and 32 old images (15%).
  Epoch 7 was selected. Epoch zero is a single-pass initialization.
- The speed comparison includes changing from two passes in 0.27 (original
  and mirrored) to one pass in 0.28. It cannot isolate attention as a cause.

## Measured CPU results

| Input | 0.27 | 0.28 |
|---|---:|---:|
| VOC whole frames | 513/876 | 566/876 |
| VOC person recall on whole frames | 108/288 | 204/288 |
| VOC false person predictions on whole frames | 58/588 | 133/588 |
| Held-out COCO whole frames | 197/489 | 239/489 |
| VOC annotated regions | 877/1,107 | 829/1,107 |
| Previous web images | 168/194 | 168/194 |
| Median latency | 2.485 ms | 1.095 ms |
| P95 latency | 4.728 ms | 3.026 ms |
| Mean process high-water RSS | 2.621 MiB | 2.627 MiB |

Linux on a shared Intel Xeon Platinum 8573C, one pinned thread. Two fresh
processes per version in ABBA order, each with 32 warmups and 876 shuffled
frames. Each pair reuses the same order. Native inference includes normalization
and scoring but excludes image decode, resize and input/output. Latencies are
pooled by version. RAM is the mean of the two VmHWM readings per version.
The two checkpoints run in the same executable in separate processes.
The raw timings, predictions and point indices are in results28.json.

When spatial gains are forced to one, 566 VOC labels remain correct in total.
Of 70 changed predictions, 30 errors were fixed and 30 introduced, with 10
wrong under both settings. This inference-only ablation does not establish
a net accuracy benefit from the gating mechanism. On 576 positive VOC frames,
the peak falls inside a target box 431 times versus 438 for the fixed center.
For 314 COCO positives those counts are 160 versus 143. This metric ignores
the predicted class and uses no threshold. It does not measure box accuracy.

## Dataset and training replay

Software used includes Python 3.12, torch 2.16 CPU, NumPy 2.3.5, OpenCV
4.12.0, pyarrow 25.0.1, joblib, g++ on x86-64. Use NumPy with bitwise_count.
The old web images are not redistributed and their URLs were not retained.
Exact full retraining requires the original files per data.json and the two
VOC 2007 archives per START27.md. The main public test above is independent
of the web collection. Download sources into the parent directory.

```sh
sh fetch28.sh
python prep28.py old
python prep28.py voc12
python coco28.py 1 0 2 3
python enroll28.py c0 c1
cmp ../data28/enrolled.json manifest28.json
python cache28.py old c1 c0 voc12
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python train28.py
python weights28.py --save
python bench28.py
python parity28.py
python report28.py
```

manifest28.json contains source key, JPEG digest, class, split, input stage,
stage index, normalized target boxes and crop. There are 3,937 prior training
photos, 11,966 from the VOC 2012 archive and 4,097 from COCO shards 0 and 1.
The new pool was screened against all prior splits and earlier accepted
sources using SHA-256, available Flickr IDs and 64-bit horizontal difference
hashes of originals, flips and regions (Hamming distance at most four).
The inherited photos retain the previous protocol. Similar scenes may remain.

The new data use a minimum side of 16 pixels and area of 0.9% of the image.
Selection favors large objects and weights vehicle area twice. Background
means no annotations for the three targets. All eligible new vehicle examples
are retained, with randomly sampled person and background examples filling
the remaining slots. Small objects and mixed classes are underrepresented.
The separate 489-photo evaluation uses COCO train shards 2 and 3 withheld
from optimization. It excludes mixed target classes, screens against the
other pools and caps each class at 175. Only 17 bicycle photos qualified.
It is not the official COCO benchmark. The 876 VOC frames are a subset of
the 1,107 region sources. Do not sum the test counts.

Images are subject to their respective source terms. The distribution contains
code, numerical checkpoints, metadata and results, without the training images.
Sources: [PASCAL VOC 2007](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/),
[PASCAL VOC 2012](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/)
(Everingham et al.) and [COCO](https://huggingface.co/datasets/detection-datasets/coco)
(Lin et al., detection-datasets conversion).
