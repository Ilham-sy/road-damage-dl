#!/usr/bin/env bash
# Full pipeline: data -> EDA -> 2 detectors -> 7 classifiers -> dashboard
set -e
cd "$(dirname "$0")"
pip install -r requirements.txt
[ -d data/rdd2022_yolo/images ] || bash src/get_data.sh
python src/eda.py
python src/train_detection.py --model yolo11n --epochs 20 --imgsz 416
python src/train_detection.py --model yolov8n --epochs 20 --imgsz 416
python src/train_classifiers.py
python src/collect_results.py
streamlit run app/streamlit_app.py
