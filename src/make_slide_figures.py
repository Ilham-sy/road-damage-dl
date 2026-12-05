"""Large-font versions of the key charts for the presentation slides (figures/slide_*.png)."""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES, FIG = ROOT / "results", ROOT / "figures"
CLASSES = ["Longitudinal crack", "Transverse crack", "Alligator crack", "Pothole"]
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
plt.rcParams.update({"font.size": 20, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlesize": 22, "figure.facecolor": "#fbfaf7", "axes.facecolor": "#fbfaf7"})

# 1. classifier comparison
cl = json.loads((RES / "classification.json").read_text())
df = pd.DataFrame(cl["results"]).sort_values("macro_f1")
short = {"Transfer learning (YOLO11n-cls)": "Transfer learning", "K-Nearest Neighbours": "K-nearest neighbours",
         "Logistic Regression": "Logistic regression", "Gradient Boosting": "Gradient boosting",
         "Random Forest": "Random forest", "CNN from scratch": "CNN from scratch", "SVM (RBF)": "SVM (RBF)"}
fig, ax = plt.subplots(figsize=(11, 6.2))
cols = ["#2a78d6" if f == "Deep learning" else "#9aa5b1" for f in df.family]
ax.barh([short[m] for m in df.model], df.macro_f1, color=cols, height=0.7)
for i, (f1, acc) in enumerate(zip(df.macro_f1, df.accuracy)):
    ax.text(f1 + 0.01, i, f"{f1:.2f}", va="center", fontsize=20, fontweight="bold")
ax.set_xlim(0, 1.08)
ax.set_xlabel("Macro-F1 on 911 test patches (each class counts equally)")
ax.tick_params(axis="y", length=0)
handles = [plt.Rectangle((0, 0), 1, 1, color="#2a78d6"), plt.Rectangle((0, 0), 1, 1, color="#9aa5b1")]
ax.legend(handles, ["Deep learning", "Classical ML"], loc="lower center", bbox_to_anchor=(0.45, 1.0), ncol=2, frameon=False)
fig.tight_layout(); fig.savefig(FIG / "slide_model_comparison.png", dpi=110); plt.close(fig)

# 2. confusion matrix of best classifier
best = cl["results"][0]
cm = np.array(best["confusion"]); cmn = cm / cm.sum(1, keepdims=True)
fig, ax = plt.subplots(figsize=(7.4, 6.6))
ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
lab = ["Longit.", "Transv.", "Alligator", "Pothole"]
ax.set_xticks(range(4), lab); ax.set_yticks(range(4), lab)
for i in range(4):
    for j in range(4):
        ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center", fontsize=19,
                color="white" if cmn[i, j] > 0.5 else "#1a1a1a")
ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
for s in ax.spines.values():
    s.set_visible(False)
fig.tight_layout(); fig.savefig(FIG / "slide_confusion.png", dpi=110); plt.close(fig)

# 3. detection per-class mAP50 (if both detectors are done)
det = {m: json.loads((RES / f"detection_{m}.json").read_text()) for m in ["yolo11n", "yolov8n"]
       if (RES / f"detection_{m}.json").exists()}
if det:
    fig, ax = plt.subplots(figsize=(11, 6.2))
    x = np.arange(4); w = 0.38
    for k, (m, colr, name) in enumerate([("yolo11n", "#2a78d6", "YOLO11n"), ("yolov8n", "#9aa5b1", "YOLOv8n")]):
        if m not in det:
            continue
        vals = [next((v for c, v in det[m]["per_class_mAP50"].items() if c.startswith(cls)), 0) for cls in CLASSES]
        bars = ax.bar(x + (k - 0.5) * w, vals, w, color=colr, label=name, edgecolor="#fbfaf7", linewidth=2)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=17)
    ax.set_xticks(x, ["Longitudinal", "Transverse", "Alligator", "Pothole"])
    ax.set_ylabel("mAP@50 on 396 test photos"); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "slide_detection_per_class.png", dpi=110); plt.close(fig)
print("ok")

# 4. Experiment 3: before vs after retraining with close-up potholes
ce_path = RES / "closeup_experiment.json"
if ce_path.exists():
    ce = json.loads(ce_path.read_text())
    groups = [("Close-up potholes\n(249 test photos)", "closeup_test", "mAP50"),
              ("Road photos, all damage\n(396 test photos)", "rdd_test", "mAP50"),
              ("Road photos, potholes\n(396 test photos)", "rdd_test", "pothole_mAP50")]
    fig, ax = plt.subplots(figsize=(11, 6.2))
    x = np.arange(len(groups)); w = 0.38
    for k, (when, colr, name) in enumerate([("before", "#9aa5b1", "Before (RDD only)"),
                                            ("after", "#2a78d6", "After (+ close-ups)")]):
        vals = [ce[when][ts][key] for _, ts, key in groups]
        bars = ax.bar(x + (k - 0.5) * w, vals, w, color=colr, label=name, edgecolor="#fbfaf7", linewidth=2)
        for bb, v in zip(bars, vals):
            ax.text(bb.get_x() + bb.get_width() / 2, v + 0.015, f"{v:.2f}", ha="center", fontsize=18, fontweight="bold")
    ax.set_xticks(x, [g[0] for g in groups], fontsize=17)
    ax.set_ylabel("mAP@50"); ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    fig.tight_layout(); fig.savefig(FIG / "slide_closeup_experiment.png", dpi=110); plt.close(fig)
    print("closeup chart ok")
