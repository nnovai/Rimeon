#define TRACKER_LIBRARY
#include "tracker.cpp"
#include <cassert>
int main() {
  Track t;
  t.start({10, 12, 20, 30});
  for (int i = 1; i <= 8; i++)
    t.observe({10 + 3 * i, 12 + 2 * i, 20, 30});
  auto p = t.forecast();
  assert(p.x == 37 && p.y == 30);
  t.start({236, 114, 20, 30});
  t.dx = 7;
  t.dy = 3;
  assert(t.forecast().x == 236 && t.forecast().y == 114 && t.id == 2);
  Engine e;
  Image x{};
  Box b;
  float prob = -1;
  for (int i = 0; i < 10; i++)
    assert(!e.step(x, b, prob));
  // Seed one accepted stationary object against the empty reference.
  e.track.start({80, 40, 32, 40});
  e.track.age = 10;
  e.anchor = e.track.box;
  e.anchoredAt = e.tick;
  for (int j = 40; j < 80; j++)
    for (int k = 80; k < 112; k++)
      for (int c = 0; c < 3; c++)
        x[3 * (j * W + k) + c] = 200;
  for (int i = 0; i < 18; i++) {
    prob = -1;
    assert(e.step(x, b, prob));
  }
  assert(e.track.id == 1);
  x.fill(0);
  for (int i = 0; i < 12; i++) {
    prob = -1;
    e.step(x, b, prob);
  }
  assert(!e.track.live);
}
