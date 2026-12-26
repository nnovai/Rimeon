set -eu
for file in rimeon retina; do
 g++ -std=c++17 -O3 -march=native -ffast-math -mprefer-vector-width=512 "$file.cpp" -o "$file"
done
taskset -c "${CPU:-1}" python bench25.py "$@"
