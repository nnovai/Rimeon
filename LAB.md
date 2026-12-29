# Rimeon Vision 0.27 offline photo test

The default **Ayrıntılı** mode combines the selected Rimeon CNN with a second classifier.
**Hızlı** runs the selected CNN alone. Choose 0.27 or 0.26 in the CNN menu. This change is confined to the
photo lab. The native video engine, tracker and original CNN weights are unchanged.

## Build

Run from the project root with Python 3, Node.js for the optional numeric test,
and ImageMagick's `convert`. Tested with ziglang 0.17.1, numpy 2.3.5,
onnx 1.24.0 and playwright 1.62.0.

```sh
python -m pip install ziglang==0.17.1 numpy onnx playwright
curl -fL https://media.githubusercontent.com/media/onnx/models/main/validated/vision/classification/mobilenet/model/mobilenetv2-12.onnx -o mobile.onnx
python make_lab.py Rimeon-Vision-Test-0.27.html
```

The packer checks the SHA-256 digest of the ONNX graph before extracting weights.
Open the standalone HTML locally. WebAssembly SIMD is required for detailed mode.
A visible warning accompanies fallback to fast mode. No network service is used.
The file embeds the two compiled C++ kernels, weights, licenses and four example
illustrations. Photos, queries and manual labels stay in the browser.

## Method

Both branches receive the same 96 × 96 BGR pixels from the full image or a manual
crop. Rimeon averages mirrored logits. The auxiliary model uses bilinear resampling
to 224 × 224 and ImageNet normalization. Upsampling cannot recover lost details.
The ONNX Model Zoo [MobileNetV2](https://github.com/onnx/models/tree/main/validated/vision/classification/mobilenet)
weights are covered by [Apache 2.0](Apache-2.0.txt). In this build the convolution
weights use signed 8-bit storage per output channel, with floating-point evaluation.
The last linear layer is folded into the four-class head already in
`MobileNetV2.npz` (see `prepare24.py`). The auxiliary payload is 2,346,704 bytes.
The combined score gives one share to Rimeon and two to the stronger auxiliary
classifier. The ratio is a design choice, without calibration. The auxiliary model was not retrained. Keyword queries only select what to display.

## Historical 0.26.1 browser regression

The following table is from 0.26.1. The same test on a 0.27 lab now selects
0.27 by default. See [0.27 measurements](START27.md) for the new protocol.

```sh
python -m playwright install chromium
python test_detail.py Rimeon-Vision-Test-0.27.html
```

Optionally append a Chromium executable path. Requires the original 194 images
listed in split 3 of `data.json` relative to the parent of this repository.
These images are not redistributed. The test verifies each file hash, checks
mode switching and query invariance, then runs both modes offline on each JPEG.

| Mode | Correct | Person recall | False person predictions | Median analysis |
|---|---:|---:|---:|---:|
| Fast | 172/194 (88.66%) | 32/40 | 4/154 | 49 ms |
| Detailed | 191/194 (98.45%) | 40/40 | 3/154 | 148.5 ms |

Confusion counts in Chromium 158.0.8127.0. Rows are labels and each prediction
tuple follows background, person, car, bicycle order.

| Actual | Fast | Detailed |
|---|---|---|
| Background | 41, 3, 1, 6 | 49, 2, 0, 0 |
| Person | 2, 32, 3, 3 | 0, 40, 0, 0 |
| Car | 0, 0, 51, 0 | 0, 0, 51, 0 |
| Bicycle | 1, 1, 2, 48 | 0, 1, 0, 51 |

This is a reused regression set. It has informed model development, so scores
cannot establish independent accuracy or performance on occluded people in
general. A separate private photo was checked manually and excluded from the table.
The browser decodes and resizes original images, which can give different results
from the earlier OpenCV raw-input benchmark. Time is the median of one warmed
pass on a shared CPU using the page timer, including inference and fusion, excluding
file decoding and initial canvas resizing. These are not mobile or video benchmarks.
The UI reports relative class scores. It cannot localize, count or identify people.

## Numeric check for the original fast path


Given the local 194-image photo.raw from 0.24, run the commands below. The reference images are not redistributed.

```sh
python -c 'from make_lab import *; build(Path("/tmp"))'
g++ -std=c++17 -O3 -march=native -ffast-math -mprefer-vector-width=512 rimeon.cpp -o /tmp/native
/tmp/native 24.bin < photo.raw > /tmp/preds
node test_lab.cjs /tmp/infer.wasm photo.raw /tmp/preds
```

All 194 top labels agreed on identical BGR96 inputs. Maximum absolute difference versus the printed scores was below 0.000001. This checks implementation agreement only.
