# Rimeon Vision 0.29 · Retina V2

[Turkish interactive report](Rimeon-0.29.html) · [Previous experiment](START28.md)

This experimental photo classifier accepts a small peripheral image and a
higher-resolution view. It returns a single label from background, person,
car and bicycle. A focus marker is a cell center. The rectangles indicate
where the classifier sampled more pixels. They are not detection boxes.

## Quick start

Run from the repository root. The ZIP includes the generated native weight
files and a standalone lab. A source checkout stores lossless text weights.
Python 3 and NumPy suffice to audit results and reconstruct both models.

```sh
python weights28.py
python weights29.py
python test29.py
python report29.py
g++ -std=c++17 -O3 -march=native -ffast-math photo29.cpp -o photo29
./photo29 29.bin --on < views.pair
```

Each record in views.pair contains one raw BGR96 image immediately followed by
a BGR192 image of the same source, unsigned bytes, row-major, three interleaved
channels, no header. Both sizes are independently resized from the full image.
Modes --on and --memory consume this pair. Modes --off and --map consume only
96 × 96 × 3 bytes per example. The first two modes use the higher resolution
image only when a second look is requested. The optional memory mode reuses
only the immediately preceding bit-identical pair and never skips a changed
pixel. It does not implement cross-frame tracking. Standard output fields are
label, first peak, time in microseconds, four relative scores, additional reads,
second candidate index and memory hit. Peaks are row-major indices in a 6 × 6
grid. A candidate may exist even if it is never actually sampled.

To build the offline lab install ImageMagick convert, ziglang 0.17.1 and
Playwright. No external model or server is needed to run the generated HTML.

```sh
python lab29.py Rimeon-Vision-Test-0.29.html
python -m playwright install chromium
python smoke29.py Rimeon-Vision-Test-0.29.html
```

The browser records timings for one call per mode. Its scaling and timing
differ from the native tests. The manual two-window inspection is an optional
diagnostic excluded from the measurements. Repeating the exact same input
can reuse the last set of results. Select remeasure to bypass the cache.

## How it works

1. Start from the 0.28 CNN. Layer seven now produces three learned spatial
   scores per cell. A soft training target uses the annotated object's center
   and size. No test boxes enter the CNN or select a crop in full-frame mode.
2. The strongest local score across the three classes produces a gain map.
   The gain combines a uniform 60% component with 40% normalized squared
   positive mass. The final convolution is pooled with these gains. All cells
   are still evaluated in the peripheral pass.
3. For an adjusted top-two logit gap below 0.45, take a 96 × 96 region of
   the 192 × 192 view at the strongest cell, clipping the window to the image.
   Blend equal shares of the global and local logits. If the gap is still
   below 0.20, evaluate a second high-scoring region with its window origin
   at least 64 pixels from the first. Then the global, first and second
   contributions are 50%, 30% and 20%. Every pass uses the same CNN.
4. In all 0.29 comparisons the fixed logit offsets are +0.25 for background
   and −0.40 for person. Off sets gains to one and disables regional reads.
   Map uses learned gains without zoom. On enables both. The binary contains
   all trained parameters and eight calibration values, for 468,740 bytes.

## Findings and limits

| Full image test | 0.28 | Off | Map | On |
|---|---:|---:|---:|---:|
| VOC, correct / 876 | 566 | 573 | 579 | 570 |
| VOC, persons / 288 | 204 | 158 | 164 | 160 |
| VOC, false person predictions / 588 | 133 | 70 | 76 | 78 |
| Previous COCO, correct / 489 | 239 | 221 | 230 | 242 |
| Fresh COCO, correct / 438 | 239 | 245 | 253 | 254 |

On the VOC set, full V2 gave 65.07% accuracy versus 65.41% with it disabled.
The map alone did better there. On the fresh COCO set the full version gained
nine correct predictions over off. The 0.28 comparison includes new training
and calibration, so lower false alarm counts cannot be attributed to the
retina alone. The new model missed more people. It did not reach 75% accuracy,
85% person recall or fewer than 70 false person alarms on the 876 VOC frames.
It met the native median latency and model-size targets on this host.

| Native timing | 0.28 | Off | On |
|---|---:|---:|---:|
| Median ms | 1.025 | 0.980 | 1.4145 |
| P95 ms | 2.875 | 2.688 | 4.297 |
| Mean peak process RSS, MiB | 2.625 | 2.650 | 2.775 |

A shared Intel Xeon Platinum 8573C running Linux, one pinned CPU, native
C++17, same compiler flags, 32 warmups followed by 876 shuffled frames per
process. Two runs per mode, in forward then reverse order. Reported latency
pools both runs. RAM averages their VmHWM readings. File I/O, decoding, creating
the two input sizes and browser rendering are excluded. Reading the selected
regions and any additional CNN calls are included. Building a 192px input has
an extra cost for a real pipeline. No cache hits are used for benchmarking.
There were 603 zero-zoom frames, 191 one-zoom and 82 two-zoom frames. These
are photo measurements on a server, not throughput claims for a mobile device.

## Public replay without training data

Run the first two weight reconstruction commands. Python with NumPy and OpenCV
plus g++ is needed. The fresh set also uses pyarrow. Each replay verifies the
source digests, paired input digest, four per-photo results and automatic peaks
and read counts. Resampling versions or floating-point near-ties can affect
exact equality on other systems.

```sh
mkdir -p ../data27 ../data29
curl -fL https://data.brainchip.com/dataset-mirror/voc/VOCtest_06-Nov-2007.tar -o ../data27/voc07test.tar
python verify29.py whole
curl -fL https://huggingface.co/datasets/detection-datasets/coco/resolve/main/data/train-00004-of-00040-1df1755d6f7c9b17.parquet -o ../data29/c4.pq
python verify29.py fresh
```

For native/browser parity, run smoke29.py with --parity after preparing the
whole set. The release check covered the first 80 paired frames, including
all three read counts, and compared scores and both selected positions.

## Training history

No new training data were added. The 20,000 training and 410 validation
sources remain those of manifest28.json. The original full training procedure
depends on private web photos that are not distributed. See START28.md for
data staging and dependencies. The runtime model and the two public replays
do not depend on those private files.

The first stage updated the last two convolutions and heads for nine epochs.
An exploratory run on the older sets showed a substantial person recall
regression. That candidate's results and settings remain in trial29.json and
trialcal29.json. The second stage unfroze two more convolutions for seven
epochs. Each epoch also included 5,400 training crops. Stage checkpoints
minimize validation log loss weighted 65% full, 25% region, 10% legacy.
The first stage selected epoch 5 and the second selected epoch 1. The final
calibration used only the 378 full validation frames. It searched logit offsets,
gap thresholds and local blending while penalizing missed people and false
alarms and limiting mean extra reads to 0.45 on validation. See tune29.py.

The old sets informed development. The 438-photo evaluation comes from a
separate COCO shard excluded from training, tuning and the first trial. It
is a custom held-out subset of COCO train, not an official benchmark.
After rejecting overlaps and mixed target classes it includes 180 background,
180 person, 68 car and only 10 bicycle images. Eligibility excludes some tiny
targets. The 1,107-region test overlaps the 876 full photos. Do not aggregate
these test sets. The report shows each separately.

Full reproduction in a scratch checkout, after the original 0.28 staging and
obtaining the two files above:

```sh
python prep29.py
python fresh29.py
python train29.py
python refine29.py
python -c 'from bench29 import build; build()'
python tune29.py
python bench29.py --no-build
python report29.py
```

Training and benchmarking overwrite their outputs. Inputs are subject to
their respective terms. Sources include [VOC 2007](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/),
[VOC 2012](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2012/) and
[COCO](https://huggingface.co/datasets/detection-datasets/coco).
