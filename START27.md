# Rimeon Vision 0.27 · expanded photo training

[Turkish benchmark report](Rimeon-0.27.html) · [Offline lab](LAB.md)

The fast classifier keeps its architecture, parameter count and input size.
The new checkpoint continues training from the project's 23.pt, also used in
0.26 and 0.26.1. The optional MobileNetV2 branch stays frozen and supplies no
training labels. This release changes photo inference only.

## Try the checkpoint without training

With Python and NumPy installed, run from the repository root.

```sh
python weights27.py
python test27.py
g++ -O3 -march=native -ffast-math -std=c++17 rimeon.cpp -o rimeon
./rimeon 27.bin < frames.raw
```

Each input is 96 × 96, 8-bit interleaved BGR with no header. The text weights
round-trip to the 467,928-byte native model. The original 24.bin remains usable.
Follow LAB.md for the HTML build. Run `python smoke27.py Rimeon-Vision-Test-0.27.html`
after installing Playwright and Chromium. Optional extra arguments specify
a Chromium executable and an image to test locally.

## Data and training

- Old web photo counts are 855 train, 32 validation, 194 regression test.
  The separate 60-photo pilot stays excluded. See BENCHMARK.md.
- The new [VOC 2007](https://www.robots.ox.ac.uk/~vgg/projects/pascal/VOC/voc2007/)
  images use the trainval archive for training and validation, and the test
  archive only for evaluation. Before filtering, IDs divisible by ten go to
  validation within trainval. Class caps and filtering are in data27.py.
- One view per new source, cropped with a 17% margin on each side.
  Tiny and difficult targets are excluded. To select a region when multiple
  objects occur, vehicle box areas count twice. Background means none of the
  three target labels occurs in the annotations. It can contain other objects.
- The filter screens exact SHA-256, available Flickr IDs, and full-frame and
  crop difference hashes within five bits including flips. It also checks
  against the old photos. Similar scenes can still cross splits. The images
  are not distributed here. Their own terms apply separately from the code.
- New counts are 3,082 train, 378 validation and 1,107 test. manifest27.json
  lists VOC ID, source SHA-256, class, split and half-open crop coordinates.
- Fine-tuning uses all 3,937 training sources per epoch, random horizontal
  flips, scale and translation jitter, brightness and contrast changes,
  partial random occlusion, inverse square root class weighting and AdamW.
  There are ten epochs. Model selection uses 25% old and 75% new validation
  log loss. Epoch zero is the unmodified baseline. train27.json records both.
- The archive includes no user photos. Restoring the original web collection
  relative to the parent directory per data.json is necessary for exact
  retraining and the original 194-photo comparison. Those old URLs are missing.
  You can audit saved outcomes, build the lab and use the new model without them.

## Reproduce from the original inputs

Work in a copy as training replaces checkpoints and benchmark files.
Tested with Python 3.12, PyTorch 2.16 CPU, NumPy 2.3.5, OpenCV 4.12.0,
joblib, ONNX 1.24.0 and ziglang 0.17.1. Also obtain mobile.onnx per LAB.md.
Use a C++17 compiler on x86-64 for bench27.py.

```sh
mkdir -p ../data27
curl -fL https://data.brainchip.com/dataset-mirror/voc/VOCtrainval_06-Nov-2007.tar -o ../data27/voc07full.tar
curl -fL https://data.brainchip.com/dataset-mirror/voc/VOCtest_06-Nov-2007.tar -o ../data27/voc07test.tar
python data27.py
cmp ../data27/manifest.json manifest27.json
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python train27.py
python weights27.py --save
python bench27.py
python full27.py
python report27.py
```

The single-thread C++ photo predictions in scores27.json pair each item with
the same image for both models. Entries 0 through 193 are old photos, followed
by the new VOC crops in manifest order. Keys starting with 24 denote the
0.26.1 baseline. Keys starting with 27 denote this checkpoint. Detail scores
combine the small model and the same auxiliary network in a 1:2 ratio.
Native floating-point evaluation and OpenCV resizing can differ from the browser.
The test measures class prediction given a region, not detection.

whole27.json uses a subset of the same test IDs with only one target category
or no target. It stores ID, expected label, previous CNN prediction, new CNN
prediction. This pass uses the original whole frame without any supplied box.
The 876 entries overlap the main test and must not be counted as additional
independent observations.

Dataset credit: M. Everingham, L. Van Gool, C. K. I. Williams, J. Winn and
A. Zisserman, The PASCAL Visual Object Classes Challenge 2007 (VOC2007) Results.

## Independent replay of the 1,107-region fast test

Only the VOC 2007 **test** archive is needed for this check. Download it to
`../data27/voc07test.tar` as above, then run `python verify27.py` with NumPy,
OpenCV and g++ installed. This hashes the selected source JPEGs, reconstructs
the regions from the bundled manifest and runs both CNNs. It compares each
predicted label against the recorded label for that model. No training data,
MobileNet, browser or local lab file is required. Floating-point and resizing
differences across platforms can change near-ties.

## Measured outcomes

| Fast CPU model | 0.26.1 | 0.27 |
|---|---:|---:|
| VOC test, selected regions | 548/1,107 | 877/1,107 |
| Person recall on those regions | 71/300 | 231/300 |
| VOC test, whole-image subset | 380/876 | 513/876 |
| Person recall on whole-image subset | 85/288 | 108/288 |
| Previous regression set | 171/194 | 168/194 |

The area supplied to the classifier matters. In the full-frame subset the new
CNN missed 180 out of 288 person examples. The old
regression set also lost three correct predictions. On the new region test
the auxiliary blend achieved 796/1,107, below the fast model's 877/1,107. On
the old set the blend achieved 191/194. Full-frame detection of small targets
and the gap between photo sources remain open problems.
