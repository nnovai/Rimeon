#!/bin/sh
set -eu
export OPENBLAS_NUM_THREADS=1
python3 prepare30.py
python3 tools/train_head.py build/train.npz build/val.npz head30.bin --epochs 20 > training30.json
