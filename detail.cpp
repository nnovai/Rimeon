// Photo-only MobileNetV2 auxiliary path. NHWC activations, packed HWIO kernels.
struct Layer {
  int side, in, out, k, stride, depth, relu, add, save;
};
#include "plan.h"

alignas(16) static unsigned char packed[bytes], image[96 * 96 * 3];
alignas(16) static float a[112 * 112 * 96], b[112 * 112 * 96];
alignas(16) static float skip[56 * 56 * 24], kernel[320 * 1280];
static float logits[4];

extern "C" unsigned char *pixels() { return image; }
extern "C" unsigned char *weights() { return packed; }

// Half-pixel bilinear sampling, BGR96 to normalized RGB224.
struct Axis {
  int lo, hi;
  float t;
};
static Axis axis(int index) {
  float x = (index + .5f) * (96.f / 224.f) - .5f;
  if (x <= 0) return {0, 0, 0};
  if (x >= 95) return {95, 95, 0};
  return {int(x), int(x) + 1, x - int(x)};
}
static void resize() {
  constexpr float mean[] = {.485f, .456f, .406f};
  constexpr float stddev[] = {.229f, .224f, .225f};
  for (int y = 0; y < 224; ++y) {
    Axis v = axis(y);
    for (int x = 0; x < 224; ++x) {
      Axis u = axis(x);
      for (int c = 0; c < 3; ++c) {
        auto row = [&](int i) {
          auto src = image + i * 288 + 2 - c;
          return src[u.lo * 3] * (1 - u.t) + src[u.hi * 3] * u.t;
        };
        float p = row(v.lo) * (1 - v.t) + row(v.hi) * v.t;
        a[(y * 224 + x) * 3 + c] = (p / 255 - mean[c]) / stddev[c];
      }
    }
  }
}

// For dense convolutions, keep 8 outputs in registers through the dot product.
using Vec = float __attribute__((vector_size(16), aligned(4), may_alias));
static inline void dense(float *dst, const float *src, const float *w,
                         int in, int out) {
  for (int j = 0; j < out; j += 8) {
    auto d = reinterpret_cast<Vec *>(dst + j);
    Vec u = d[0], v = d[1];
    for (int k = 0; k < in; ++k) {
      auto f = reinterpret_cast<const Vec *>(w + k * out + j);
      u += src[k] * f[0];
      v += src[k] * f[1];
    }
    d[0] = u;
    d[1] = v;
  }
}

extern "C" float *infer() {
  resize();
  float *src = a, *dst = b;
  const unsigned char *ptr = packed;
  for (const Layer &l : layers) {
    int n = l.side, ci = l.in, co = l.out, m = n / l.stride;
    const float *bias = reinterpret_cast<const float *>(ptr);
    const float *scale = bias + co;
    int width = l.depth ? 1 : ci;
    int rows = l.k * l.k * width;
    auto q = reinterpret_cast<const signed char *>(scale + co);
    for (int r = 0; r < rows; ++r)
      for (int j = 0; j < co; ++j)
        kernel[r * co + j] = q[r * co + j] * scale[j];
    ptr += co * (8 + rows);
    if (l.save)
      for (int i = 0; i < n * n * ci; ++i) skip[i] = src[i];
    for (int y = 0; y < m; ++y)
      for (int x = 0; x < m; ++x) {
        int offset = (y * m + x) * co;
        float *out = dst + offset;
        for (int j = 0; j < co; ++j) out[j] = bias[j];
        for (int ky = 0; ky < l.k; ++ky)
          for (int kx = 0; kx < l.k; ++kx) {
            int yy = y * l.stride + ky - l.k / 2;
            int xx = x * l.stride + kx - l.k / 2;
            if (yy < 0 || xx < 0 || yy >= n || xx >= n) continue;
            const float *in = src + (yy * n + xx) * ci;
            const float *w = kernel + (ky * l.k + kx) * width * co;
            if (l.depth) {
              for (int j = 0; j < co; ++j) out[j] += w[j] * in[j];
            } else {
              dense(out, in, w, ci, co);
            }
          }
        if (l.add)
          for (int j = 0; j < co; ++j) out[j] += skip[offset + j];
        if (l.relu)
          for (int j = 0; j < co; ++j)
            out[j] = out[j] < 0 ? 0 : out[j] > 6 ? 6 : out[j];
      }
    auto tmp = src;
    src = dst;
    dst = tmp;
  }
  auto fc = reinterpret_cast<const float *>(ptr);
  for (int i = 0; i < 1280; ++i) {
    float sum = 0;
    for (int j = 0; j < 49; ++j) sum += src[j * 1280 + i];
    dst[i] = sum / 49;
  }
  for (int k = 0; k < 4; ++k) {
    float z = fc[4 * 1280 + k];
    for (int i = 0; i < 1280; ++i) z += dst[i] * fc[k * 1280 + i];
    logits[k] = z;
  }
  return logits;
}
