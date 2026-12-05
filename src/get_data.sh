#!/usr/bin/env bash
# Downloads the RDD2022 China MotorBike subset (YOLO format, ~160 MB) into data/rdd2022_yolo
set -e
cd "$(dirname "$0")/.."
rm -rf /tmp/rdd_src
git clone --depth 1 --filter=blob:none --sparse https://github.com/MynameUp/RDD2022_YOLO8 /tmp/rdd_src
( cd /tmp/rdd_src && git sparse-checkout set --no-cone '/datasets/rdd2022_yolo/images/' '/datasets/rdd2022_yolo/labels/' )
mkdir -p data/rdd2022_yolo
cp -r /tmp/rdd_src/datasets/rdd2022_yolo/images /tmp/rdd_src/datasets/rdd2022_yolo/labels data/rdd2022_yolo/
rm -f data/rdd2022_yolo/labels/*.cache
cat > data/rdd2022_yolo/dataset.yaml <<EOF
path: $(pwd)/data/rdd2022_yolo
train: images/train
val: images/val
names:
  0: Longitudinal crack (D00)
  1: Transverse crack (D10)
  2: Alligator crack (D20)
  3: Pothole (D40)
EOF
echo "Done: $(ls data/rdd2022_yolo/images/train | wc -l) train / $(ls data/rdd2022_yolo/images/val | wc -l) val images"
