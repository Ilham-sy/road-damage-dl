# RoadScan AI: Intelligent Road Damage Detection and Classification Using Deep Learning

DSA4050 Deep Learning term paper - USIU-Africa.

A deep learning system that looks at a road photo and finds, boxes and names four kinds of damage:

| Code | Damage | Colour in the app |
|------|--------|-------------------|
| D00 | Longitudinal crack | blue |
| D10 | Transverse crack | orange |
| D20 | Alligator crack | green |
| D40 | Pothole | yellow |

## What is in this folder

```
road-damage-dl/
├── app/streamlit_app.py      interactive dashboard (RoadScan AI)
├── src/
│   ├── get_data.sh           downloads the RDD2022 subset (about 160 MB)
│   ├── eda.py                step 2: data mining / exploration -> results/eda.json, figures/
│   ├── train_detection.py    step 3a: trains YOLO11n or YOLOv8n detectors
│   ├── train_classifiers.py  step 3b: 5 classical ML models vs 2 deep learning models
│   ├── add_closeup_potholes.py  step 3c: adds 1,243 close-up pothole photos to the data
│   ├── train_closeups.py     step 3c: retrains YOLO11n on the combined data, before/after test
│   ├── make_slide_figures.py large-font charts for the slides
│   └── collect_results.py    copies best weights + training curves for the dashboard
├── models/                   trained weights (ready to use, no training needed)
├── results/                  all metrics as JSON / CSV
├── figures/                  charts used in the paper and slides
├── samples/                  30 test photos + labels for the dashboard demo
├── weights/                  COCO / ImageNet pre-trained starting weights
├── requirements.txt
└── run_all.sh                runs the whole pipeline from scratch
```

## Quick start - just run the dashboard (2 minutes)

The trained models are already included, so you do not need to train anything.

1. Install Python 3.10 or newer.
2. Open a terminal in this folder and install the libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Start the dashboard:
   ```bash
   streamlit run app/streamlit_app.py
   ```
4. Your browser opens at http://localhost:8501. Try the **Live Detector** tab first.

## Tips for your own photos

The model learned from photos taken from a moving motorbike, so damage in them looks small.
A close-up photo of a pothole looks very different. Two things handle this:
1. The default model is retrained with close-up potholes (Experiment 3).
2. **Close-up photo mode** (on by default for uploads) also runs the model on a zoomed-out copy of
   your photo. With the retrained model, it raised detection on 55 cropped close-ups from 30 to 48.
If nothing is found, lower the **Confidence threshold** slider; the app also suggests a value.

## Re-run everything from scratch (to test the code)

```bash
bash src/get_data.sh          # 1. download data into data/rdd2022_yolo
python src/eda.py             # 2. data mining + charts
python src/train_detection.py --model yolo11n --epochs 20 --imgsz 416   # 3a. detector 1
python src/train_detection.py --model yolov8n --epochs 20 --imgsz 416   # 3a. detector 2
python src/train_classifiers.py                                          # 3b. 7 classifiers
python src/collect_results.py # 4. copy best weights into models/
streamlit run app/streamlit_app.py
```
or simply `bash run_all.sh`.

Training time on a 2-core laptop CPU: about 90 minutes per detector and 15 minutes for the classifiers.
With a GPU (for example Google Colab) add `--device 0` and you can afford `--epochs 100`, which gives higher mAP.

## Results summary

**Experiment 1 - detection (396 unseen test photos, 20 epochs on CPU)**

| Model | mAP@50 | mAP@50-95 | Pothole mAP@50 | Params | ms / photo (CPU) |
|-------|--------|-----------|----------------|--------|------------------|
| YOLO11n (deployed) | 0.869 | 0.517 | 0.937 | 2.61 M | 31 |
| YOLOv8n | 0.868 | 0.537 | 0.870 | 3.14 M | 35 |

**Experiment 2 - classifying cropped damage patches (911 test patches)**

| Model | Family | Accuracy | Macro-F1 |
|-------|--------|----------|----------|
| Transfer learning (YOLO11n-cls) | Deep learning | 0.965 | 0.960 |
| Gradient Boosting | Classical ML | 0.950 | 0.938 |
| CNN from scratch | Deep learning | 0.942 | 0.934 |
| SVM (RBF) | Classical ML | 0.932 | 0.912 |
| Logistic Regression | Classical ML | 0.896 | 0.867 |
| Random Forest | Classical ML | 0.902 | 0.838 |
| K-Nearest Neighbours | Classical ML | 0.890 | 0.821 |

**Experiment 3 - fixing close-up photos (domain shift)**

The first model missed close-up photos of potholes (it learned tiny potholes seen from a motorbike).
YOLO11n was retrained for 12 more epochs on RDD2022 plus 994 close-up pothole photos
(Gala et al., 2020, https://github.com/jaygala24/pothole-detection), keeping 249 close-ups for testing.

| mAP@50 | Before | After |
|--------|--------|-------|
| Close-up potholes (249 test photos) | 0.011 | 0.617 |
| Road photos, all damage (396) | 0.869 | 0.853 |
| Road photos, potholes only (396) | 0.937 | 0.872 |

A pothole is now found in 241 of 249 unseen close-ups (before: 7). This model
(`models/yolo11n_closeups_best.pt`) is the dashboard's default. To re-run:
`python src/add_closeup_potholes.py` then `python src/train_closeups.py --epochs 12`.

Full numbers: `results/detection_*.json`, `results/closeup_experiment.json`, `results/classification.json`, or the **Model Arena** tab.
Note: YOLO11n training was interrupted after epoch 5 and resumed from its checkpoint
(`python src/train_detection.py --model yolo11n --resume`); the schedule is unchanged.

## Data source

RDD2022 (Arya et al., 2024, Geoscience Data Journal, doi:10.1002/gdj3.260), China MotorBike subset,
in the YOLO-format copy at https://github.com/MynameUp/RDD2022_YOLO8 (80/20 train/test split).
