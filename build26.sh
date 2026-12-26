set -eu
for target in retina tracker; do
  g++ -std=c++17 -O3 -march=native -ffast-math -mprefer-vector-width=512 "$target.cpp" -o "$target"
done
