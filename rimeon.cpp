// CPU inference for Rimeon 23.pt. One stream per process, raw BGR96.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <string>
using namespace std;
using Frame = array<unsigned char, 96 * 96 * 3>;
using Scores = array<float, 4>;
alignas(64) static float a[96 * 96 * 4], b[96 * 96 * 4];
constexpr int countWeights(int i, int o) { return (9 * i + 1) * o; }
constexpr int N = countWeights(3, 16) + countWeights(16, 16) +
                  countWeights(16, 32) + countWeights(32, 32) +
                  countWeights(32, 48) + countWeights(48, 48) +
                  countWeights(48, 64) + countWeights(64, 64) + 1028;
static float model[N];

template <int H, int I, int O, int S>
void conv(const float *x, float *y, const float *&w) {
  auto bias = w + 9 * I * O;

  // Reuse each filter across six output columns. Copy one padded row block.
  constexpr int width = (H + 2) * I;
  alignas(64) float rows[3 * width] = {};
  for (int r = 0; r < H; r += S) {
    for (int j = 0; j < 3; j++) {
      auto row = rows + j * width + I;
      if (r + j >= 1 && r + j <= H)
        copy_n(x + (r + j - 1) * H * I, H * I, row);
      else
        fill_n(row, H * I, 0.f);
    }
    for (int c = 0; c < H; c += 6 * S) {
      alignas(64) float acc[6][O];
      for (auto &v : acc)
        copy_n(bias, O, v);
      auto f = w;
      for (int j = 0; j < 3; j++)
        for (int i = 0; i < 3 * I; i++, f += O) {
          auto p = rows + j * width + c * I + i;
#pragma GCC unroll 6
          for (int l = 0; l < 6; l++) {
            for (int u = 0; u < O; u++)
              acc[l][u] += p[l * S * I] * f[u];
          }
        }
      for (auto &v : acc)
        for (float t : v)
          *y++ = max(0.f, t);
    }
  }
  w = bias + O;
}
inline const float *features(const Frame &frame, int flip, float *fine30=nullptr) {
  for (int j = 0; j < 96; j++)
    for (int k = 0; k < 96; k++)
      for (int t = 0; t < 3; t++)
        a[(96 * j + k) * 3 + t] =
            frame[(96 * j + (flip ? 95 - k : k)) * 3 + t] / 127.5f - 1;
  const float *w = model;
  conv<96, 3, 16, 2>(a, b, w);
  conv<48, 16, 16, 1>(b, a, w);
  conv<48, 16, 32, 2>(a, b, w);
  conv<24, 32, 32, 1>(b, a, w);
  conv<24, 32, 48, 2>(a, b, w);
  conv<12, 48, 48, 1>(b, a, w);
  if (fine30) copy_n(a, 144*48, fine30);
  conv<12, 48, 64, 2>(a, b, w);
  conv<6, 64, 64, 1>(b, a, w);
  return w;
}
Scores predict(const Frame &frame) {
  Scores z{};
  for (int flip : {0, 1}) {
    const float *w = features(frame, flip);
    for (int u = 0; u < 4; u++) {
      float s = w[1024 + u];
      for (int i = 0; i < 36; i++)
        for (int c = 0; c < 64; c++)
          s +=
              a[i * 64 + c] * w[u * 256 + c * 4 + i / 18 * 2 + (i % 6) / 3] / 9;
      z[u] += s * .5f;
    }
  }
  float m = *max_element(z.begin(), z.end()), sum = 0;
  for (auto &s : z)
    sum += (s = exp(s - m));
  for (auto &s : z)
    s /= sum;
  return z;
}
// Compare with the last evaluated frame, so slow drift accumulates.
bool similar(const Frame &x, const Frame &y) {
  int tiles[144] = {}, sum = 0;
  for (int j = 0; j < 96; j++)
    for (int k = 0; k < 96; k++) {
      int d = 0;
      for (int t = 0; t < 3; t++) {
        int i = (j * 96 + k) * 3 + t;
        d += abs(x[i] - y[i]);
      }
      tiles[j / 8 * 12 + k / 8] += d;
      sum += d;
    }
  return sum <= 2 * int(x.size()) &&
         *max_element(tiles, tiles + 144) <= 12 * 192;
}
#ifndef RIMEON_LIBRARY
int main(int argc, char **argv) {
  bool cache = argc == 3 && string(argv[2]) == "--memory";
  if (argc != 2 && !cache) {
    cerr << "Usage: rimeon 24.bin [--memory] < frames.raw\n";
    return 1;
  }
  ifstream f(argv[1], ios::binary);
  char tag[8];
  if (!f.read(tag, 8) || string(tag, 8) != "RIM24F32" ||
      !f.read((char *)model, sizeof model) || f.peek() != EOF) {
    cerr << "Invalid weights\n";
    return 2;
  }
  Frame x, anchor{};
  Scores scores{};
  int age = 5, label = 0;
  while (cin.read((char *)x.data(), x.size())) {
    auto start = chrono::steady_clock::now();
    bool hit = cache && age < 5 && scores[label] >= .8f && similar(x, anchor);
    if (hit)
      age++;
    else {
      scores = predict(x);
      label = max_element(scores.begin(), scores.end()) - scores.begin();
      if (cache) {
        anchor = x;
        age = 0;
      }
    }
    double us =
        chrono::duration<double, micro>(chrono::steady_clock::now() - start)
            .count();
    cout << label << " " << hit << " " << us;
    for (float s : scores)
      cout << " " << s;
    cout << "\n";
  }
  if (cin.gcount() || !cin.eof()) {
    cerr << "Incomplete frame\n";
    return 3;
  }
  ifstream status("/proc/self/status");
  string line;
  while (getline(status, line))
    if (line.find("VmHWM:") == 0)
      cerr << line << endl;
}
#endif
