#!/bin/sh
set -eu
mkdir -p ../data28
curl -fL --retry 2 'https://data.brainchip.com/dataset-mirror/voc/VOCtrainval_11-May-2012.tar' -o ../data28/voc12.tar
curl -fL --retry 2 'https://huggingface.co/datasets/detection-datasets/coco/resolve/cf0b22332314a937e9dc8a1957b21725430bb41d/data/train-00000-of-00040-67e35002d152155c.parquet' -o ../data28/c0.pq
curl -fL --retry 2 'https://huggingface.co/datasets/detection-datasets/coco/resolve/cf0b22332314a937e9dc8a1957b21725430bb41d/data/train-00001-of-00040-2c2b33b9504aa843.parquet' -o ../data28/c1.pq
curl -fL --retry 2 'https://huggingface.co/datasets/detection-datasets/coco/resolve/cf0b22332314a937e9dc8a1957b21725430bb41d/data/train-00002-of-00040-58e30306870b1de7.parquet' -o ../data28/c2.pq
curl -fL --retry 2 'https://huggingface.co/datasets/detection-datasets/coco/resolve/cf0b22332314a937e9dc8a1957b21725430bb41d/data/train-00003-of-00040-a77e00648e423963.parquet' -o ../data28/c3.pq
