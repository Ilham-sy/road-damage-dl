# RoadScan AI — Intelligent Road Damage Detection and Classification Using Deep Learning

## 1. Summary, author and course

I built a system that looks at an ordinary photo of a road and automatically finds, draws a box
around, and names the damage in it — cracks and potholes — using deep learning (a family of
machine learning methods built from layered neural networks that learn their own visual features
instead of being told what to look for by a human). Underneath, two different neural networks are
compared for the "find and box" job (called **object detection**: deciding both *what* is in a
photo and *where*, by drawing a box — a **bounding box** — around it), and seven different models,
from simple statistical ones to deep ones, are compared for a second job: naming the type of damage
once it has already been cut out of the photo. I packaged the result in an interactive dashboard,
**RoadScan AI**, where anyone can upload a road photo, see the damage boxed and graded, or simulate
a whole road survey. Every number, chart and screenshot in this document comes directly from this
project's own code, data and results files — nothing here is estimated or made up.

**Author:** Ilham Mohamed, Student ID 670152
**Course:** DSA4050_XA Deep Learning term paper, BSc Data Science and Analytics, USIU-Africa

| Code | Damage | Colour in the app |
|------|--------|--------------------|
| D00 | Longitudinal crack | blue |
| D10 | Transverse crack | orange |
| D20 | Alligator crack | green |
| D40 | Pothole | yellow |

---

## 2. The problem I solved, and why it matters

Roads crack and pothole long before anyone officially notices. The app's own "About the Project"
tab cites a concrete number for why this matters where I live: Kenya's road register lists about
161,451 km of roads, and in 2016, 56% of that network was already in poor condition (Kenya Roads
Board, RSIP II, 2018). Most of that damage is still found the slow way — an engineer driving the
route and looking. That is slow, depends on who is looking that day, and expensive to do often, so
a small crack quietly grows into a pothole long before it is written down anywhere.

A **pothole** is a bowl-shaped hole where the road surface has fully broken away — the most urgent
kind of damage, because it can damage vehicles or cause accidents. A **crack** is damage where the
surface has split but not yet fully failed; this project separates cracks into three patterns
(longitudinal — running along the direction of travel; transverse — running across it; and
alligator — a dense mesh of interconnected cracks that looks like reptile skin and means the road's
base layer is failing underneath). Catching a crack while it is still a crack, instead of after it
has become a pothole, is far cheaper to repair — which is the whole motivation for automatic,
frequent, cheap detection instead of occasional manual inspection.

Deep learning fits this problem well for a few concrete reasons (also from the app's "About"
tab): a crack is a pattern spread across thousands of pixels, and a **convolutional neural network**
(a **CNN** — a neural network built from layers that slide small filters across the image to learn
visual patterns like edges, textures and shapes, instead of a human hand-designing what to look
for) learns to recognise that pattern directly from examples, instead of needing someone to write
rules like "a crack is a dark, thin, long shape." Detection, rather than only classification, means
the system answers *what* the damage is and *where* it is in one pass, which is exactly what a
repair crew needs — a location, not just a label. And because the kind of network used here is
small enough to run on an ordinary laptop CPU in milliseconds, it is realistic to imagine it running
on a phone mounted on any vehicle, turning routine trips into a road-condition sensor.

## 3. Screenshots of the app

I captured these directly from the running dashboard with a small Playwright script
(`scripts/capture_screenshots.py`, described in section 12), so they show the app exactly as it
behaves, including real model output on a real test photo.

### 🔍 Live Detector — comparing the model to a human's own labels

![Live Detector, comparing the model's boxes to the human ground-truth labels](images/app/01_live_detector_test_image.png)

I designed this page to be the first thing anyone sees: pick any of the 30 held-out test photos
(photos the model never trained on) and see, side by side, how a human originally labelled the
damage versus what the model predicts, with a confidence percentage on every box the model draws.
Underneath, I show a single "Road Health Score" out of 100 so a non-technical viewer gets an
instant verdict, not just a wall of boxes.

### 🔍 Live Detector — a photo I uploaded myself

![Live Detector after uploading a real pothole photo and running detection](images/app/02_live_detector_upload.png)

Here I uploaded one of the project's own test photos as if it were a brand-new phone photo, to show
what happens on the "Upload your own photo" path end to end: the model finds the pothole, draws an
orange box with its confidence, and the table below spells out a plain-language recommended repair
action for whatever was found.

### 🧭 Road Survey — simulating a whole route at once

![Road Survey batch view with a health-score chart per segment and a repair priority list](images/app/03_road_survey.png)

I built this page to answer a different question than the first one: not "what is in this one
photo" but "out of many photos along a route, which stretches should be repaired first." It scans
every photo, scores each one, and sorts the worst segments to the top of a repair priority list,
which is the page a road agency would actually use.

### 📊 Dataset Explorer — what the training data looks like

![Dataset Explorer showing class balance, box size, damage location and a labelled-photo browser](images/app/04_dataset_explorer.png)

I added this page so the dashboard is honest about where its knowledge comes from: the exact class
counts, how big each damage type typically is, where in the photo damage tends to appear, and a
browsable gallery of real labelled training photos, filterable by damage type.

### 🏆 Model Arena — every model compared head to head

![Model Arena showing the detector comparison table, per-class accuracy, and training curves](images/app/05_model_arena.png)

This is the page I built to make the project's actual experiments inspectable rather than just
claimed in a report: the full detector comparison table, the 7-way classifier leaderboard with a
confusion matrix, and the before/after close-up retraining experiment, all with their own charts.

### 💡 About the Project — the reasoning behind the whole pipeline

![About the Project page explaining the problem, the pipeline, and the Road Health Score formula](images/app/06_about.png)

I wrote this page as the plain-language explanation of *why* the project exists and how the single
headline number — the Road Health Score — is actually calculated, including its exact formula.

## 4. The data

### Where it comes from

The underlying photos and labels come from **RDD2022** (Arya et al., 2024, *Geoscience Data
Journal*, `doi:10.1002/gdj3.260`), a public road-damage dataset built for the IEEE Big Data 2022
Crowdsensing-based Road Damage Detection Challenge. RDD2022 as a whole spans several countries; this
project uses only one slice of it, the **China MotorBike subset** — real smartphone photos of road
surfaces taken from a moving motorbike, each photo already hand-labelled by the dataset's authors
with one box per piece of damage. I pulled that subset specifically from a community-maintained
copy of RDD2022 that is already converted into the YOLO label format this project's code expects,
hosted at `github.com/MynameUp/RDD2022_YOLO8`, which also provides a ready-made 80/20 train/test
split. `src/get_data.sh` downloads just the `images/` and `labels/` folders of that repository
(about 160 MB) into `data/rdd2022_yolo/`.

### Folders, files and label format

Once downloaded, the data sits as:

```
data/rdd2022_yolo/
├── images/{train,val}/*.jpg     the road photos, 512 x 512 px
├── labels/{train,val}/*.txt     one label file per photo, same filename stem
└── dataset.yaml                 paths + class names, read by every training/eval script
```

Each label `.txt` file has one line per damage box, in the standard **YOLO format**:
`class_id x_center y_center width height`, where `class_id` is 0–3 (mapped to D00/D10/D20/D40 as in
the table above) and the other four numbers are all normalised to the 0–1 range relative to the
photo's width and height, so the same label file works no matter what size the photo is actually
decoded at.

### The numbers (from `results/eda.json`, computed by `src/eda.py`)

| | |
|---|---|
| Total images | 1,977 |
| Training images | 1,581 |
| Validation ("test") images | 396 |
| Images with zero labelled damage | 43 |
| Total labelled damage boxes | 4,650 |
| Mean damages per image | 2.35 |
| Max damages in a single image | 14 |
| Original photo size | 512 × 512 px |
| Class imbalance ratio (most vs least common class) | 11.4× |

Damage boxes by class (overall, then split by train/val, from `results/eda.json`):

| Class | Total boxes | Train | Test (val) | Median box size (% of photo area) | Median box shape (width ÷ height) |
|-------|-------------|-------|------------|-------------------------------------|--------------------------------------|
| Longitudinal crack (D00) | 2,678 | 2,144 | 534 | 4.41% | 0.34 (tall and thin) |
| Transverse crack (D10) | 1,096 | 903 | 193 | 2.69% | 6.00 (wide and flat) |
| Alligator crack (D20) | 641 | 512 | 129 | 17.19% | 1.36 (roughly square, largest area) |
| Pothole (D40) | 235 | 180 | 55 | 0.21% (tiny) | 0.74 |

### Choices about what I left out

I used only the single-country, single-camera-angle China MotorBike slice of RDD2022 — not the
dataset's other countries or camera types — because that is the slice this project's data pipeline
and the community YOLO-format mirror both target consistently. I kept the 43 images that have no
labelled damage at all rather than removing them, since YOLO-style detectors benefit from seeing
genuine "nothing here" examples during training, not only positive ones. I did not re-balance the
raw detection data itself (e.g. by discarding extra longitudinal-crack images) — instead, as
section 7 explains, I compensated for the 11.4× imbalance inside the *classification* models, since
that is the task where I saw it hurt a model most clearly.

## 5. How I prepared the data

**Step 1 — parse every label file into a tidy table.** `src/eda.py` reads all 1,977 label `.txt`
files and turns every one of the 4,650 individual damage lines into a row of a single table —
class, normalised position, width, height, computed box area as a percentage of the photo, and
width-to-height ratio — saved as `results/annotations.csv`. *Before:* thousands of small per-image
text files. *After:* one 4,651-row CSV that every later script reads instead of re-parsing labels.
I did this so every downstream step (cropping, classification, diagnostics) shares one consistent
source of truth for "where is the damage and how big is it."

**Step 2 — cut out each damage box as its own image patch, for the classification task.**
`src/train_classifiers.py`'s `build_crops()` function turns the detection task's data into a
different kind of task: instead of "find damage in a whole photo," it asks "given a patch that is
already known to contain one piece of damage, what type is it?" For every one of the 4,650 boxes,
it expands the box by 10% padding on each side (so a little surrounding road surface is visible, not
just the exact labelled pixels), crops it out of its source photo, then **letterboxes** it — resizes
it so its longer side becomes 64 pixels and pastes it, centred, onto a 64×64 grey square (the grey
value 114 matches the padding colour YOLO itself uses) — so a long thin crack is not squashed into a
square and loses its shape, which is itself an informative visual clue. *Before:* 4,650 damage boxes
living inside 1,977 full photos. *After:* 3,739 training crops and 911 validation crops, each a
fixed 64×64 pixel image, split along the exact same train/val boundary as the original photos (so no
photo's crops leak between train and validation).

**Step 3 — build a combined dataset to fix a blind spot (Experiment 3).** `src/add_closeup_potholes.py`
downloads a second, external dataset of 1,243 web photos of potholes (Gala et al., IVCNZ 2020,
`github.com/jaygala24/pothole-detection`) — mostly close-up photos, a very different framing from
RDD2022's motorbike-mounted camera. Every one of its labels is relabelled from its own single class
to this project's class 3 (Pothole), the 1,243 photos are shuffled with a fixed random seed (42, for
reproducibility) and split 80/20. *Before:* RDD2022 alone (1,581 train / 396 val). *After:* a
combined dataset of 1,581 + 994 = 2,575 training images and 396 + 249 = 645 validation images, plus
a separate 249-image close-up-only test set held out purely for measuring the new skill. I did this
specifically because, as section 7 explains, the original model essentially could not see a pothole
in a close-up photo at all.

## 6. What I found in the data

![Class balance: longitudinal cracks dominate, potholes are rare](figures/class_balance.png)

Longitudinal cracks (2,678 boxes) outnumber potholes (235 boxes) by more than 11 to 1. This single
number — the 11.4× imbalance ratio from `results/eda.json` — is why several of the classification
models in section 7 use class-balanced weighting: without it, a model could reach high *overall*
accuracy just by being good at the common class and ignoring potholes almost entirely.

![Box size by class: alligator cracks cover the largest area of the photo, potholes the smallest](figures/box_size.png)

Alligator cracks typically cover the largest share of the photo (median 17.19%), while potholes are
tiny (median 0.21% of the photo). That near-100× size gap between the largest and smallest damage
type is a real challenge for any detector — small objects are generally the hardest thing for object
detection networks to find reliably, which foreshadows the domain-shift problem in Experiment 3.

![Heatmap of where damage boxes tend to sit in the frame](figures/location_heatmap.png)

Damage is concentrated in the lower-middle part of the frame — unsurprising, since that is roughly
where the road surface sits relative to a camera mounted on a motorbike looking slightly downward.

![Sample RDD2022 photos with their human-drawn ground-truth boxes, two per class](figures/sample_grid.png)

This grid is a sanity check as much as a chart: two real labelled example photos per class, with
their ground-truth boxes drawn on top, confirming visually that the labels line up correctly with
what is actually in the photo before any model ever sees this data.

**What this tells me:** the dataset is small, imbalanced, and dominated by one visually "easy," large
class and a few visually "hard," rare, tiny ones — which directly shapes which models I expected to
struggle (section 9 confirms this: every model's weakest class, by F1 score, is either Alligator
crack or Pothole).

## 7. How the system works — the models, their settings, and why

**Deep learning**, again, is the umbrella term for all of the neural-network-based approaches below
(as opposed to **classical machine learning**, which learns from numeric features a human designs by
hand, rather than from raw pixels). **Transfer learning** means starting a network from weights
already trained on a large, different dataset — here, either COCO (a large dataset of everyday
object photos used to pretrain the detectors) or ImageNet (a large dataset of general photo
categories used to pretrain the classification backbone) — instead of starting from random numbers,
so the network already understands basic visual concepts like edges and textures before it ever sees
a road photo.

### Experiment 1 — object detection: YOLO11n vs YOLOv8n

**YOLO** ("You Only Look Once") is a family of object-detection networks that predict every box and
its class in a single pass over the image, rather than scanning it twice. The "n" in YOLO11n /
YOLOv8n stands for "nano" — the smallest, fastest version Ultralytics offers, chosen here
specifically because it is realistic to run on an ordinary laptop CPU or eventually a phone. I
compared two architectures released a year apart — YOLOv8n (2023) and YOLO11n (2024) — to see
whether the newer one is actually better on this specific problem, not just in general benchmarks.

Both (`src/train_detection.py`) start from COCO-pretrained weights (`weights/yolo11n.pt` /
`weights/yolov8n.pt`) and are fine-tuned identically:

| Setting | Value |
|---|---|
| Epochs (one full pass through all 1,581 training photos) | 20 |
| Image size fed to the network | 416 × 416 px |
| Batch size (photos processed together per training step) | 16 |
| Device | CPU |
| Random seed | 42 |
| Patience (epochs to wait for improvement before stopping early) | 50 — effectively off for a 20-epoch run |

A note from `results/detection_yolo11n.json`: YOLO11n's training run was interrupted after epoch 5
and resumed from its saved checkpoint (`python src/train_detection.py --model yolo11n --resume`);
the schedule itself was unchanged by the interruption.

### Experiment 2 — classifying an already-cropped damage patch: 7 models head to head

This is a different, smaller task than detection: given one of the 64×64 crops from section 4, name
its damage type. I compared **5 classical machine learning models** against **2 deep learning
models** (`src/train_classifiers.py`).

The 5 classical models all see the same two hand-made feature types rather than raw pixels: **HOG**
(Histogram of Oriented Gradients — a feature that summarises which direction the edges point inside
small patches of the image, good at capturing a crack's *shape*) concatenated with a colour histogram
(16 bins per Hue/Saturation/Value channel).

| Model | Key settings |
|---|---|
| Logistic Regression | C = 0.05, up to 3,000 iterations, class-balanced weighting |
| K-Nearest Neighbours | looks at the 7 most similar training crops, weighted by distance |
| Random Forest | 400 decision trees, balanced-subsample class weighting |
| Gradient Boosting (HistGradientBoosting) | 100 boosting rounds, learning rate 0.15, max 15 leaves per tree, class-balanced |
| SVM (RBF kernel) | C = 5, class-balanced weighting |

The 2 deep learning models learn directly from raw pixels instead:

- **CNN from scratch** — a small convolutional network I designed and trained from nothing (no
  pretraining): three blocks of (convolution → batch-normalisation → ReLU activation) repeated
  twice then max-pooled, with 32 → 64 → 128 channels, global-average-pooled and finished with a
  dropout (0.3) + linear classifier head. Trained for 30 epochs with the AdamW optimiser, a
  OneCycleLR **learning-rate schedule** (the learning rate — how large a step the optimiser takes
  each update — rises then falls smoothly over training, a standard trick for training a small
  network quickly and stably), label smoothing of 0.05 (slightly softens the training targets so the
  model is not pushed to be overconfident), and loss weights set inversely proportional to how common
  each class is, to directly counter the 11.4× imbalance.
- **Transfer learning (YOLO11n-cls)** — rather than designing a classifier myself, I fine-tuned
  Ultralytics' own `yolo11n-cls.pt`, a YOLO11n backbone already pretrained on ImageNet for
  classification, for 15 epochs at image size 96×96 (the crops are already only 64×64, so a much
  larger input size would add nothing).

### Experiment 3 — fixing close-up photos (domain shift)

**Domain shift** means a model performs worse because the real-world data it is used on looks
systematically different from the data it was trained on — not because the task itself changed. I
discovered exactly this problem: RDD2022's photos are all taken from a moving motorbike, so a
pothole in them typically covers only 0.21% of the photo (section 5). A photo someone takes by
walking up and pointing their phone straight at one pothole looks nothing like that — and sure
enough, the original YOLO11n model found almost nothing in 249 held-out close-up test photos (mAP@50
of 0.011 — barely different from finding nothing at all).

I added a model retrained specifically to fix this: `src/train_closeups.py` takes the
*already-trained* `models/yolo11n_best.pt` (not the original COCO weights — a further, short,
targeted fine-tune, not training from scratch) and continues training it for 12 more epochs on the
combined RDD2022 + close-up dataset from section 4, at the same image size (416), batch size (16)
and CPU device as Experiment 1. The result, saved as `models/yolo11n_closeups_best.pt`, is the
dashboard's default, recommended model, because it recovers most of the missed close-up skill for
only a small cost on the original benchmark (full numbers in section 8).

The dashboard adds one more trick of its own on top of this retrained model, for uploaded photos
specifically: a **close-up mode** that runs the model a second time on a zoomed-out copy of the
photo — the original photo pasted into the middle of a grey canvas 2.5× larger in each dimension, so
a close-up pothole ends up looking roughly the same *relative* size as it did during training. The
two passes' results are then merged and overlapping duplicate boxes for the same damage are removed
with **non-maximum suppression** (NMS — when two or more predicted boxes heavily overlap and claim
the same piece of damage, only the most confident one is kept). This mode is on by default only for
uploaded photos, not the app's own built-in test images, since those were already captured from a
motorbike exactly like the training data.

## 8. How I tested and evaluated it

For **detection** (Experiment 1 and 3), I used the standard object-detection metrics:

- **Precision** — of every box the model drew, what fraction were actually correct.
- **Recall** — of every real damage that exists, what fraction the model actually found.
- **IoU** (Intersection-over-Union) — how much a predicted box and the true box overlap, used to
  decide whether a prediction "counts" as a correct match for a real damage at all.
- **mAP@50** (mean Average Precision at an IoU threshold of 0.5) — the single headline detection
  accuracy number, averaged across all four damage classes, using a fairly lenient overlap
  requirement.
- **mAP@50-95** — a stricter version, averaged across ten overlap thresholds from 0.5 up to 0.95, so
  it rewards boxes that fit tightly, not just roughly.
- **Inference time** (milliseconds per photo on CPU) and **parameter count** (millions of learned
  numbers in the network — a rough proxy for how big and how fast the model is).

For **classification** (Experiment 2), I used:

- **Accuracy** — the fraction of crops the model named correctly.
- **F1 score** (per class) — the harmonic mean of precision and recall for one specific class.
- **Macro-F1** — the F1 score averaged *equally* across all four classes, regardless of how common
  each one is. I treat this, not plain accuracy, as the fairer headline number, precisely because of
  the 11.4× class imbalance: a model could reach high accuracy mostly by being good at the common
  Longitudinal-crack class alone, and macro-F1 is designed not to let that hide poor performance on
  the rare classes.
- **Weighted-F1** — F1 averaged, but weighted by how common each class actually is (a middle ground
  between accuracy and macro-F1).
- **Confusion matrix** — a 4×4 table showing, for every true class, what the model predicted
  instead, so I can see exactly which damage types get mixed up with each other.

All evaluation in every experiment used the validation ("test") split that was already set aside and
never trained on (396 photos for detection, 911 crops for classification, 249 photos for the
close-up experiment) — the same split throughout the project, so numbers are directly comparable
across models.

## 9. Results

### Experiment 1 — object detection (396 unseen test photos, 20 epochs, CPU)

| Model | mAP@50 | mAP@50-95 | Precision | Recall | Pothole mAP@50 | Params (M) | ms / photo (CPU) | Train time (CPU) |
|-------|--------|-----------|-----------|--------|-----------------|------------|-------------------|-------------------|
| **YOLO11n** (2024, deployed) | 0.869 | 0.517 | 0.828 | 0.801 | 0.937 | 2.61 | 30.8 | 78.7 min |
| YOLOv8n (2023) | 0.868 | 0.537 | 0.855 | 0.818 | 0.870 | 3.14 | 35.0 | 79.2 min |

In practice: both networks find and correctly box roughly 87% of real damage at a lenient overlap
threshold, in about the same training time, but YOLO11n does it with about 17% fewer parameters and
~12% faster inference, while being noticeably better specifically at potholes (0.937 vs 0.870) —
which is why YOLO11n, not YOLOv8n, is the one I built Experiment 3 on top of.

![Macro-F1 (bars) and accuracy (dots) for all 7 classifiers, deep learning in blue](figures/model_comparison.png)

### Experiment 2 — classifying cropped damage patches (911 test patches)

| Model | Family | Accuracy | Macro-F1 | Weighted-F1 | Training time |
|-------|--------|----------|----------|-------------|----------------|
| **Transfer learning (YOLO11n-cls)** | Deep learning | 96.5% | 0.960 | 0.965 | 292.4 s |
| Gradient Boosting | Classical ML | 94.9% | 0.938 | 0.949 | 134.1 s |
| CNN from scratch | Deep learning | 94.2% | 0.934 | 0.943 | 566.8 s |
| SVM (RBF) | Classical ML | 93.2% | 0.912 | 0.931 | 4.0 s |
| Random Forest | Classical ML | 90.2% | 0.838 | 0.896 | 10.4 s |
| Logistic Regression | Classical ML | 89.6% | 0.867 | 0.897 | 1.5 s |
| K-Nearest Neighbours | Classical ML | 89.0% | 0.821 | 0.885 | 0.0 s |

In practice: the best deep learning model (transfer learning) beats the best classical model
(Gradient Boosting) by about 2 accuracy points and 2 macro-F1 points — a real but modest gap,
earned at roughly double the training time (292s vs 134s). The gap is far larger for the *weakest*
classical models: K-Nearest Neighbours' Pothole F1 is only 0.667 and Random Forest's is 0.690,
against the transfer-learning model's 0.973 — exactly the rare-class weakness the imbalance in
section 5 predicts.

![Confusion matrix of the best classifier (Transfer learning, YOLO11n-cls)](figures/confusion_best_classifier.png)

### Experiment 3 — fixing close-up photos (domain shift)

| Test set | Before retraining | After retraining |
|---|---|---|
| Close-up potholes (249 held-out photos) — mAP@50 | 0.011 | **0.617** |
| Road photos, all damage (396) — mAP@50 | 0.869 | 0.853 |
| Road photos, potholes only (396) — mAP@50 | 0.937 | 0.872 |

![Before vs after retraining on close-up potholes, three test sets](figures/slide_closeup_experiment.png)

In practice: before this retrain, the model essentially never recognised a close-up pothole photo
at all. After 12 extra epochs of fine-tuning on 994 extra close-up photos, it recovers most of that
missing skill (0.011 → 0.617 mAP@50), while only giving up a modest amount of accuracy on the
original road-photo benchmark it was already good at (0.869 → 0.853 overall, 0.937 → 0.872 on
potholes specifically). That trade — a large real-world capability gain for a small benchmark cost
— is why `yolo11n_closeups_best.pt` is the dashboard's recommended default model.

## 10. The key lesson from this project

The single most important thing I learned is that a model's own benchmark number can be dangerously
misleading about how it behaves in the real world. YOLO11n scored a strong 0.937 mAP@50 specifically
on potholes, by every measure a model I could be proud of — yet on close-up photos, exactly the kind
of photo an ordinary person would actually take of a pothole they care about, it scored 0.011,
essentially failing completely. The benchmark and the real use case had silently drifted apart
(**domain shift**), and no amount of staring at the validation table would have revealed it, because
the validation set itself was drawn from the same motorbike-camera distribution the model was
already good at. I only found the problem by deliberately testing the model on a differently-framed
dataset. The fix was comparatively cheap — about 1,000 extra photos and 12 more epochs — but finding
the need for it at all was the real lesson: a model is only as general as the data it was tested on,
and a high accuracy number is a claim about *that* data, not about the world.

## 11. Responsible use

**Bias (where the training data comes from).** Every training photo in this project comes from one
country and one specific camera setup — the China MotorBike subset of RDD2022, photographed from a
motorbike. Yet the app itself frames its motivating use case around Kenyan roads (section 1's
statistics). That is a real, acknowledged mismatch: a model trained entirely on one country's roads,
materials, lane-marking conventions, and camera angle has no guarantee of performing the same way on
a different country's roads, and I have not tested it on any photos outside this dataset's own
distribution. Experiment 3 is direct evidence of exactly this kind of failure happening even *within*
the same country's data, just with a different camera framing — so I would expect at least as large
a gap, possibly larger, moving to a genuinely different country.

**Privacy.** The underlying photos are ordinary street-level photography and can incidentally
contain people, vehicles, and number plates. Neither RDD2022 nor this project's own pipeline applies
any face- or plate-blurring step at any stage — not in `src/eda.py`, not in the crop-building code,
not in the dashboard. Anyone using this for a real survey of real roads should add an anonymisation
step before storing or sharing the resulting photos.

**Safety.** The dashboard itself warns about this directly: when it finds nothing, it explicitly
says that does *not* prove the road is healthy, since very close, angled, or unusual photos can be
missed. A missed detection (false negative) risks a false sense of security about a road that still
needs repair; a false detection (false positive) risks misdirecting limited repair budget. The
confidence and overlap (IoU) sliders let a user trade these off, but there is no universally correct
setting — I would recommend a lower confidence threshold (more flagged candidates, fewer misses,
more false alarms for a human to then check) for any survey where safety is the primary concern.

**Fairness across damage types.** With no demographic data involved, "fairness" here means fairness
across the four damage classes, and the 11.4× imbalance (section 5) makes this concrete: every
classical model's weakest class, by F1 score, is Pothole or Alligator crack — the two rarest, most
safety-critical types. I handled this, as far as I could, by giving every classical model
class-balanced weighting, giving the CNN inverse-frequency loss weights, and by reporting and
comparing models primarily on macro-F1 rather than plain accuracy throughout this document — a
choice specifically meant to stop good performance on the common class from hiding bad performance
on the rare ones.

## 12. The app, tab by tab

Start it with `streamlit run app/streamlit_app.py` from the project root; it opens at
`localhost:8501` in your browser. Everything below is also visible in section 2's screenshots.

**Sidebar — Controls (always visible, affects every tab):**
1. **Detection model** — choose between the three trained detectors (`YOLO11n + close-ups
   (retrained)`, `YOLO11n (2024)`, `YOLOv8n (2023)`); the close-up-retrained one is pre-selected and
   marked recommended.
2. **Confidence threshold** (0.05–0.90, default 0.25) — hides any predicted box the model is less
   sure about than this. Lower it if you expect the model to be missing something.
3. **Overlap (IoU) threshold** (0.2–0.9, default 0.5) — how much two predicted boxes may overlap
   before the weaker one is discarded as a duplicate.
4. **Close-up photo mode** (on by default) — runs the extra zoomed-out pass described in section 7,
   for your own uploads.

**🔍 Live Detector.** Choose "Pick a test image" to browse the 30 built-in, never-trained-on test
photos (or hit "🎲 Random road"), or "Upload your own photo" to try any jpg/png. Toggle "Compare
with human labels" to see the original ground-truth boxes side by side with the model's prediction
(test images only, since uploads have no ground truth). Below the image: a Road Health Score card,
how many damages were found, the single worst damage type, inference time, a full table of every
detection with a plain-language recommended repair action, and a button to download the annotated
image.

**🧭 Road Survey (batch).** Simulates scanning many photos from one route at once. Choose "Use test
images" (pick how many of the 30 with a slider) or "Upload several photos," then click "🚗 Run
survey." You get: total photos scanned, average health score, total damages found, how many segments
fall below the repair line (score < 65); a bar chart of health score per segment with a dashed
"repair line"; a breakdown of damage types found; a sortable repair-priority table (worst segments
first); thumbnail images of the four worst segments with their boxes drawn; and a CSV download of
the full survey.

**📊 Dataset Explorer.** Read-only exploration of the training data itself: headline metrics (image
counts, box counts, imbalance ratio), a filterable chart of box counts by class (hatched = test
split), a box-size-by-class chart, a heatmap of where damage sits in the frame, a scatter of box
width vs height by class, and an expandable "Browse labelled photos" gallery filterable by damage
type.

**🏆 Model Arena.** The three experiments from this document, interactive: Round 1 is the detector
comparison table plus a per-class accuracy chart and a selectable training-curve chart (choose which
metric to plot over the 20 training epochs). Round 2 is the 7-classifier leaderboard, a selectable
confusion matrix, an expandable "how the CNN learned" epoch-by-epoch chart, and an expandable full
results table. Round 3 is the close-up before/after comparison with its own chart.

**💡 About the Project.** The plain-language explanation of the problem, why deep learning fits it,
the overall pipeline, a severity-to-action reference table, and the exact Road Health Score formula
with an example gauge.

### The Road Health Score, exactly

The dashboard's single headline number starts at 100 and loses points for every detected damage,
weighted by how severe that type of damage is, how confident the model is, and how large the damage
is relative to the photo:

```
score = 100 − Σ (severity_weight_of_class × model_confidence × (4 + 0.5 × box_area_%))
```

Severity weights (from the app's sidebar and About page): Longitudinal crack ×1, Transverse crack
×1.5, Alligator crack ×3, Pothole ×4 — reflecting that a pothole is a more urgent safety issue than a
hairline crack. The resulting score is graded: 85+ Good, 65–84 Fair, 40–64 Poor, below 40 Critical.

## 13. Repository structure

```
road-damage-dl/
├── README.md                     this file
├── requirements.txt               Python libraries the app and pipeline need
├── run_all.sh                     runs the entire pipeline, start to finish, in order
│
├── app/
│   └── streamlit_app.py           the RoadScan AI dashboard (all 5 tabs described above)
│
├── src/
│   ├── get_data.sh                 step 1: downloads the RDD2022 China MotorBike subset
│   ├── eda.py                      step 2: parses labels, writes eda.json + annotations.csv + charts
│   ├── train_detection.py          step 3a: trains one YOLO detector (--model yolo11n | yolov8n)
│   ├── train_classifiers.py        step 3b: trains and compares all 7 classifiers
│   ├── add_closeup_potholes.py     step 3c: builds the RDD2022 + close-up-pothole combined dataset
│   ├── train_closeups.py           step 3c: retrains YOLO11n on it, evaluates before vs after
│   ├── collect_results.py          step 4: copies best weights + training curves into models/
│   ├── make_slide_figures.py       redraws key charts at presentation (large-font) size
│   └── diagnose_photo.py           standalone debug tool for one specific user photo (see below)
│
├── notebook/                      the same 9 steps as Jupyter notebooks, narrated cell by cell
│   ├── 00_get_data.ipynb ... 08_diagnose_photo.ipynb
│
├── data/                          NOT included in this repository — created by src/get_data.sh
│                                  and src/add_closeup_potholes.py when you run the pipeline
│
├── models/                        trained weights, ready to use, no training needed
│   ├── yolo11n_best.pt             detector 1, trained on RDD2022 only
│   ├── yolo11n_closeups_best.pt    detector 1, retrained on RDD2022 + close-ups (dashboard default)
│   ├── yolov8n_best.pt             detector 2, trained on RDD2022 only
│   ├── yolo11n_cls_best.pt         transfer-learning classifier (best of the 7)
│   ├── best_classical.joblib       best classical classifier (Gradient Boosting)
│   └── small_cnn.pt                the from-scratch CNN classifier's weights
│
├── weights/                       COCO / ImageNet pre-trained starting weights (before fine-tuning)
│   ├── yolo11n.pt, yolov8n.pt       COCO-pretrained detector backbones
│   └── yolo11n-cls.pt               ImageNet-pretrained classification backbone
│
├── results/                       every metric this document reports, as JSON / CSV
│   ├── eda.json, annotations.csv              data-mining output (section 5/6)
│   ├── detection_yolo11n.json, detection_yolov8n.json, detection_yolo11n_closeups.json
│   ├── training_yolo11n.csv, training_yolov8n.csv, training_yolo11n_closeups.csv   (per-epoch curves)
│   ├── classification.json                     all 7 classifiers' results (section 9)
│   └── closeup_experiment.json                 Experiment 3's before/after numbers
│
├── figures/                       charts used in this document, the paper and the slides
│   ├── class_balance.png, box_size.png, location_heatmap.png, sample_grid.png, crop_examples.png
│   ├── model_comparison.png, confusion_best_classifier.png
│   ├── slide_*.png                              large-font versions for presentation slides
│   ├── yolo11n_*.png / yolov8n_*.png            Ultralytics' own training plots per detector
│   └── dashboard_*.png                          earlier reference screenshots of the dashboard
│                                                 (kept as-is; the current screenshots used in this
│                                                 README live in images/app/ instead, see below)
│
├── samples/                       30 test photos + their labels, used by the dashboard's demo
│   ├── images/*.jpg
│   └── labels/*.txt                never used in training — a true held-out demo set
│
├── jpg/                            debug output of one src/diagnose_photo.py run on a specific
│                                   user photo (raw/rotated/confidence/close-up variants) — not part
│                                   of the main pipeline, kept as a record of that debugging session
│
├── images/                        added for this README
│   ├── app/                        the 6 dashboard screenshots used in section 2
│   └── data/                       (unused — no new chart had to be generated; section 6 reuses the
│                                    project's own existing figures/ charts instead)
│
└── scripts/                        added for this README
    └── capture_screenshots.py      regenerates images/app/*.png with Playwright (see section 13)
```

## 14. How to reproduce this on Windows

The trained models in `models/` already work with the dashboard — you only need the steps below if
you want to retrain anything from scratch or verify the pipeline yourself.

1. **Install Python 3.10 or newer**, then open a terminal (PowerShell) in the project folder.
2. **Create and activate a virtual environment:**
   ```powershell
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
3. **Install the libraries:**
   ```powershell
   pip install -r requirements.txt
   ```
4. **Download the data.** `src/get_data.sh` is a bash script (it uses `git`'s sparse-checkout
   feature), so on Windows run it through Git Bash, which ships with Git for Windows:
   ```bash
   bash src/get_data.sh
   ```
   This downloads about 160 MB into `data/rdd2022_yolo/images` and `data/rdd2022_yolo/labels`, and
   writes `data/rdd2022_yolo/dataset.yaml`.
5. **Run the pipeline, in order** (from the activated virtual environment, project root):
   ```powershell
   python src/eda.py
   python src/train_detection.py --model yolo11n --epochs 20 --imgsz 416
   python src/train_detection.py --model yolov8n --epochs 20 --imgsz 416
   python src/train_classifiers.py
   python src/collect_results.py
   ```
   On this project's recorded run (CPU), the two detectors took 78.7 and 79.2 minutes each; the five
   classical classifiers together took about 150 seconds, the CNN about 567 seconds (9.4 minutes),
   and the transfer-learning classifier about 292 seconds (4.9 minutes) — roughly 17 minutes total
   for every classifier combined (all exact numbers from `results/*.json`).
6. **(Optional) Reproduce Experiment 3**, the close-up pothole fix:
   ```powershell
   python src/add_closeup_potholes.py
   python src/train_closeups.py --epochs 12
   ```
7. **(Optional) Regenerate presentation-size charts:**
   ```powershell
   python src/make_slide_figures.py
   ```
8. **Run the dashboard:**
   ```powershell
   streamlit run app/streamlit_app.py
   ```
   It opens at `localhost:8501`.
9. **Tests.** This repository does not currently contain an automated test suite — there is no
   `tests/` folder or test runner to invoke. The closest thing to a test is `src/diagnose_photo.py`,
   a manual diagnostic tool for inspecting why the dashboard did or did not find damage in one
   specific photo (`py src/diagnose_photo.py PATH/TO/PHOTO.jpg`), not an automated correctness check.
10. **(Optional) Regenerate this README's screenshots:**
    ```powershell
    pip install playwright
    python -m playwright install chromium
    streamlit run app/streamlit_app.py --server.headless true
    python scripts/capture_screenshots.py
    ```
    Playwright is intentionally *not* added to `requirements.txt` — it is only needed to retake
    screenshots, not to run the app itself.

On a CPU-only laptop, the full pipeline (steps 4–6) took roughly 2.6 hours for both detectors
combined, plus about 17 minutes for all seven classifiers, plus about 81 minutes for the close-up
retrain — all from this project's own recorded timings, not an estimate. A GPU (for example Google
Colab) with `--device 0` would make this dramatically faster and would allow more epochs for
potentially higher accuracy.

## 15. Limitations and what I would do next

- **Single-country training data.** Every photo is from China's motorbike-mounted camera subset of
  RDD2022; I have not tested this model on photos from any other country or camera setup, and
  section 10 explains why that specifically matters given the app's own Kenya-focused framing.
- **CPU-only, short training runs.** Both detectors were trained for only 20 epochs on CPU; the
  README's own pipeline notes that a GPU would allow far more epochs (for example 100) and likely
  higher mAP. I have not tested that myself within this project.
- **The close-up fix is a partial win, not a full one.** Even after retraining, close-up pothole
  mAP@50 is 0.617 — a huge improvement over 0.011, but still well below the 0.85–0.94 mAP@50 the
  same family of model reaches on its original, matching-distribution test photos. A user's close-up
  photo can still be missed.
- **No separate held-out test set beyond the validation split.** The same 80/20 train/val split is
  used both to monitor training and to report every final metric in this document; there is no third,
  completely untouched test set, which risks a small optimistic bias in the reported numbers.
- **No automated tests**, as noted in section 13 — correctness currently depends on manual
  inspection and the one-off diagnostic script.
- **Close-up mode is a heuristic, not a trained skill.** The dashboard's "second zoomed-out pass"
  trick (section 7) is a run-time workaround, not something the network itself learned end-to-end at
  multiple scales; a model trained natively with multi-scale/close-up augmentation from the start
  might do better than this two-pass trick.

What I would try next: add road photos from outside China to directly test (not just suspect) the
geographic bias in section 10; train with a GPU for more epochs to see how much mAP is actually left
on the table; build a genuinely separate, untouched test set; and add a basic automated test (for
example, checking that each trained model's saved metrics still match re-running `.val()` on its
weights) so a future change cannot silently break something without anyone noticing.

## 16. References and acknowledgements

- Arya, D. et al. (2024). RDD2022 road damage dataset. *Geoscience Data Journal*. `doi:10.1002/gdj3.260`
- YOLO-format mirror of the China MotorBike subset used by this project: `github.com/MynameUp/RDD2022_YOLO8`
- Gala, J. et al. (2020). Pothole Dataset, IVCNZ 2020 — the close-up pothole photos used in
  Experiment 3. `github.com/jaygala24/pothole-detection`
- Kenya Roads Board. RSIP II (2018) — the road-length and road-condition statistics cited in
  section 1 and the app's "About the Project" tab.
- Libraries this project is built on (see `requirements.txt` for exact versions): Ultralytics
  (YOLOv8 / YOLO11), PyTorch and torchvision, Streamlit, Plotly, scikit-learn, scikit-image,
  OpenCV, pandas, NumPy, Matplotlib, joblib, and Pillow.
- I used Claude (Anthropic) as an AI assistant for support while building and documenting this
  project, and I reviewed and verified everything in this document myself against the project's own
  code, data and results files before publishing it.
