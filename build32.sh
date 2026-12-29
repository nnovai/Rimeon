#!/bin/sh
set -eu
g++ -std=c++17 -O3 -march=native -ffp-contract=fast photo32.cpp -o photo32
