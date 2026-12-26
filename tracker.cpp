// One short-lived focus ID per stream. No cross-camera identity.
#define RETINA_LIBRARY
#include "retina.cpp"
struct Track {
  Box box{};
  float dx = 0, dy = 0;
  int id = 0, age = 0, missing = 0, sinceCheck = 0;
  bool live = false;
  Box forecast() const {
    Box p = box;
    p.x = clamp(p.x + int(round(dx)), 0, W - p.w);
    p.y = clamp(p.y + int(round(dy)), 0, H - p.h);
    return p;
  }
  void observe(Box p) {
    dx = clamp(.65f * dx + .35f * (p.x - box.x + (p.w - box.w) * .5f), -12.f,
               12.f);
    dy = clamp(.65f * dy + .35f * (p.y - box.y + (p.h - box.h) * .5f), -12.f,
               12.f);
    box = p;
    missing = 0;
  }
  void start(Box p) {
    int next = id + 1;
    *this = Track{};
    id = next;
    live = true;
    box = p;
  }
};
struct Engine : Retina {
  Track track;
  array<unsigned char, W * H> background{}, initial{};
  Box anchor{};
  int anchoredAt = -200;
  // Only a previously accepted region can keep a motionless track alive.
  bool visible(Box p) const {
    if (p.h < 28 || p.w < 12)
      return false;
    auto &gray = history[(tick - 1) % 3];
    int count = 0;
    for (int y = p.y; y < p.y + p.h; y += 2)
      for (int x = p.x; x < p.x + p.w; x += 2) {
        int i = y * W + x;
        count += abs(gray[i] - initial[i]) > 32;
      }
    return 4.f * count > .24f * p.h * p.w;
  }
  // Compare against a slowly updated background. Freeze under the active box.
  void update() {
    if (tick > 1 && tick % 8 != 0)
      return;
    Box p = track.box;
    for (int y = 0; y < H; y++)
      for (int x = 0; x < W; x++) {
        if (track.live && x >= p.x && x < p.x + p.w && y >= p.y &&
            y < p.y + p.h)
          continue;
        int i = y * W + x, v = history[(tick - 1) % 3][i];
        background[i] = tick == 1 ? v : (15 * background[i] + v + 8) / 16;
      }
  }
  float changed(Box p) const {
    auto &gray = history[(tick - 1) % 3];
    int n = 0;
    for (int y = p.y; y < p.y + p.h; y += 2)
      for (int x = p.x; x < p.x + p.w; x += 2) {
        int i = y * W + x;
        n += abs(gray[i] - background[i]) > 26;
      }
    return 4.f * n / (p.w * p.h);
  }
  static float distance(Box p, Box q) {
    return abs(p.x - q.x + (p.w - q.w) * .5f) +
           abs(p.y - q.y + (p.h - q.h) * .5f) +
           .22f * (abs(p.w - q.w) + abs(p.h - q.h));
  }
  bool classify(const Image &a, Box p, float &prob) {
    int side = int(1.2f * max(p.w, p.h));
    Frame crop;
    int col[96];
    for (int x = 0; x < 96; x++)
      col[x] = clamp(p.x + p.w / 2 - side / 2 + x * side / 96, 0, W - 1);
    for (int y = 0; y < 96; y++) {
      int v = clamp(p.y + p.h / 2 - side / 2 + y * side / 96, 0, H - 1);
      for (int x = 0; x < 96; x++)
        copy_n(&a[(v * W + col[x]) * 3], 3, &crop[(y * 96 + x) * 3]);
    }
    auto s = predict(crop);
    prob = s[1];
    bool interior = p.x > 0 && p.x + p.w < W && p.y > 0;
    bool upright = p.h >= 1.35f * p.w && p.w <= 36;
    bool large = p.h >= 52 && p.h >= 1.15f * p.w;
    return s[1] > .42f ||
           (interior && (upright || large) && s[2] < .55f && changed(p) > .14f);
  }
  Box rejected{};
  int retry = 0;
  bool step(const Image &a, Box &focus, float &prob) {
    auto boxes = motion(a);
    update();
    if (tick == 1)
      initial = background;
    auto &tr = track;
    Box next = tr.forecast(), match{}, candidate{};
    float nearest = 10 + .38f * next.h, best = 0;
    for (auto p : boxes) {
      float aspect = float(p.h) / p.w;
      if (aspect < .85f || p.w >= 64 || p.h < 16 || p.h > 126)
        continue;
      float quality = min(aspect, 2.5f) * min(40, p.h);
      if (quality > best) {
        best = quality;
        candidate = p;
      }
      float d = distance(next, p);
      if (d < nearest) {
        nearest = d;
        match = p;
      }
    }
    if (tr.live) {
      tr.age++;
      tr.sinceCheck++;
      if (match.w) {
        tr.observe(match);
        if (tr.sinceCheck >= 18) {
          tr.sinceCheck = 0;
          if (!classify(a, match, prob)) {
            tr.live = false;
            rejected = match;
            retry = tick + 5;
          }
        }
      } else {
        tr.missing++;
        if (tr.missing <= 2)
          tr.box = next;
        tr.dx *= .5f;
        tr.dy *= .5f;
        if (tr.missing > 3) {
          if (tick - anchoredAt <= 120 && visible(anchor)) {
            focus = anchor;
            return true;
          }
          tr.live = false;
        }
      }
      if (tr.live) {
        if (match.w && match.h >= 28 && match.w >= 12 &&
            (match.h >= anchor.h * .65 || tick - anchoredAt > 20)) {
          anchor = match;
          anchoredAt = tick;
        }
        focus = tr.box;
        return true;
      }
    }
    if (best > 0 && prob < 0 &&
        (tick >= retry || distance(candidate, rejected) > 14)) {
      focus = candidate;
      if (classify(a, focus, prob)) {
        tr.start(focus);
        anchor = focus;
        anchoredAt = tick;
        return true;
      }
      rejected = focus;
      retry = tick + 5;
    }
    return false;
  }
};
#ifndef TRACKER_LIBRARY
int main(int argc, char **argv) {
  if (argc != 2)
    return 1;
  ifstream f(argv[1], ios::binary);
  char tag[8];
  if (!f.read(tag, 8) || string(tag, 8) != "RIM24F32" ||
      !f.read((char *)model, sizeof model) || f.peek() != EOF)
    return 2;
  Engine eye;
  Image frame;
  while (cin.read((char *)frame.data(), frame.size())) {
    auto start = chrono::steady_clock::now();
    Box box;
    float prob = -1;
    bool person = eye.step(frame, box, prob);
    double us =
        chrono::duration<double, micro>(chrono::steady_clock::now() - start)
            .count();
    cout << person << " " << (prob < 0) << " " << us << " " << box.x << " "
         << box.y << " " << box.w << " " << box.h << " " << prob << " "
         << (person ? eye.track.id : 0) << " " << eye.track.missing << "\n";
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
