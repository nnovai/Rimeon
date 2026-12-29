#!/bin/sh
set -eu
for n in 29 30; do
  g++ -std=c++17 -O3 -march=native photo$n.cpp -o photo$n
done
