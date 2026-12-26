// Rimeon 0.25: fixed camera pedestrian presence, BGR24 256x144.
#define RIMEON_LIBRARY
#include "rimeon.cpp"
#include <vector>
constexpr int W = 256, H = 144, G = W / 4, T = G * (H / 4);
using Image = array<unsigned char, W * H * 3>;
struct Box {
  int x = 0, y = 0, w = 0, h = 0;
};
struct Retina {
  array<array<int, W * H>, 3> history{};
  int tick = 0, hold = 0;
  Box last;
  vector<Box> motion(const Image &a) {
    array<int, T> mask{};
    auto &old = history[tick % 3];
    for (int i = 0; i < W * H; i++) {
      int v = (a[i * 3] + 2 * a[i * 3 + 1] + a[i * 3 + 2]) / 4;
      if (abs(v - old[i]) >= 23)
        mask[(i / W / 4) * G + i % W / 4]++;
      old[i] = v;
    }
    vector<Box> regions;
    if (tick++ < 3)
      return regions;
    for (int i = 0; i < T; i++)
      if (mask[i] >= 3) {
        int l = G, r = 0, t = H, b = 0;
        int q[T], n = 1;
        q[0] = i;
        mask[i] = 0;
        for (int k = 0; k < n; k++) {
          int x = q[k] % G, y = q[k] / G;
          l = min(l, x);
          r = max(r, x);
          t = min(t, y);
          b = max(b, y);
          for (int j = max(y - 1, 0); j <= min(y + 1, H / 4 - 1); j++)
            for (int u = max(x - 1, 0); u <= min(x + 1, G - 1); u++) {
              int idx = j * G + u;
              if (mask[idx] >= 3) {
                mask[idx] = 0;
                q[n++] = idx;
              }
            }
        }
        if (n >= 4 && b - t >= 2)
          regions.push_back({4 * l, 4 * t, 4 * (r - l + 1), 4 * (b - t + 1)});
      }
    return regions;
  }
  bool run(const Image &a, Box &focus, float &prob) {
    auto boxes = motion(a);
    float best = 0;
    for (auto box : boxes) {
      float aspect = float(box.h) / box.w;
      if (aspect < .85 || box.w > 80 || box.h > 126)
        continue;
      float quality = min(aspect, 2.5f) * min(40, box.h);
      if (quality > best) {
        best = quality;
        focus = box;
      }
    }
    if (best > 0 && hold <= 1 && focus.w < 64 && focus.h >= 16) {
      int side = int(1.2f * max(focus.w, focus.h));
      Frame crop;
      for (int y = 0; y < 96; y++)
        for (int x = 0; x < 96; x++) {
          int u =
              clamp(focus.x + focus.w / 2 - side / 2 + x * side / 96, 0, W - 1);
          int v =
              clamp(focus.y + focus.h / 2 - side / 2 + y * side / 96, 0, H - 1);
          copy_n(&a[(v * W + u) * 3], 3, &crop[(y * 96 + x) * 3]);
        }
      auto s = predict(crop);
      prob = s[1];
      // Motion aspect supplies a prior for upright silhouettes.
      if ((s[1] > .42f ||
           (focus.h >= 1.35f * focus.w && s[2] < .55f && focus.w <= 36)) &&
          s[2] < .7f) {
        hold = 5;
        last = focus;
      }
    }
    if (hold > 0) {
      hold--;
      focus = last;
      return true;
    }
    return false;
  }
};
#ifndef RETINA_LIBRARY
int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  ifstream f(argv[1], ios::binary);
  char tag[8];
  if (!f.read(tag, 8) || string(tag, 8) != "RIM24F32" ||
      !f.read((char *)model, sizeof model) || f.peek() != EOF)
    return 2;
  Retina eye;
  Image frame;
  while (cin.read((char *)frame.data(), frame.size())) {
    auto start = chrono::steady_clock::now();
    Box box;
    float prob = -1;
    bool person = eye.run(frame, box, prob);
    double us =
        chrono::duration<double, micro>(chrono::steady_clock::now() - start)
            .count();
    cout << person << " " << (prob < 0) << " " << us << " " << box.x << " "
         << box.y << " " << box.w << " " << box.h << " " << prob << "\n";
  }
  if (cin.gcount() || !cin.eof())
    return 3;
  ifstream status("/proc/self/status");
  string line;
  while (getline(status, line))
    if (line.find("VmHWM:") == 0)
      cerr << line << endl;
}
#endif
