"""
Step 2 - Exploratory data analysis (data mining) of the RDD2022 subset.

Outputs:
  results/eda.json         summary numbers used by the dashboard and the paper
  results/annotations.csv  one row per damage box (class, size, position)
  figures/*.png            charts for the presentation
"""
import glob
import json
import random
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "rdd2022_yolo"
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
RES.mkdir(exist_ok=True)

NAMES = {0: "Longitudinal crack", 1: "Transverse crack", 2: "Alligator crack", 3: "Pothole"}
COLORS = {0: "#2a78d6", 1: "#eb6834", 2: "#1baf7a", 3: "#eda100"}  # validated categorical palette
BGR = {k: tuple(int(v[i:i + 2], 16) for i in (5, 3, 1)) for k, v in COLORS.items()}


def load_rows():
    rows, imgs = [], []
    for split in ["train", "val"]:
        for lf in sorted(glob.glob(str(DATA / "labels" / split / "*.txt"))):
            stem = Path(lf).stem
            lines = [l.split() for l in open(lf) if l.strip()]
            imgs.append({"image": stem, "split": split, "n_boxes": len(lines)})
            for l in lines:
                c, x, y, w, h = int(l[0]), *map(float, l[1:])
                rows.append({"image": stem, "split": split, "class_id": c, "class": NAMES[c],
                             "x": x, "y": y, "w": w, "h": h, "area_pct": w * h * 100,
                             "aspect": w / max(h, 1e-6)})
    return pd.DataFrame(rows), pd.DataFrame(imgs)


def main():
    df, im = load_rows()
    df.to_csv(RES / "annotations.csv", index=False)

    counts = df.groupby(["split", "class"]).size().unstack(0).fillna(0).astype(int)
    summary = {
        "n_images": int(len(im)),
        "n_train_images": int((im.split == "train").sum()),
        "n_val_images": int((im.split == "val").sum()),
        "n_boxes": int(len(df)),
        "images_without_damage": int((im.n_boxes == 0).sum()),
        "mean_boxes_per_image": round(float(im.n_boxes.mean()), 2),
        "max_boxes_per_image": int(im.n_boxes.max()),
        "class_counts": {c: int(v) for c, v in df["class"].value_counts().items()},
        "class_counts_by_split": {c: {s: int(counts.loc[c, s]) for s in counts.columns} for c in counts.index},
        "median_box_area_pct": {c: round(float(g.area_pct.median()), 2) for c, g in df.groupby("class")},
        "median_aspect": {c: round(float(g.aspect.median()), 2) for c, g in df.groupby("class")},
        "imbalance_ratio": round(df["class"].value_counts().max() / df["class"].value_counts().min(), 1),
        "image_size": "512 x 512 px",
    }
    (RES / "eda.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    order = [NAMES[i] for i in range(4)]

    # 1. Class balance
    fig, ax = plt.subplots(figsize=(7, 4))
    vc = df["class"].value_counts().reindex(order)
    ax.barh(order, vc.values, color=[COLORS[i] for i in range(4)])
    for i, v in enumerate(vc.values):
        ax.text(v + 20, i, f"{v:,}", va="center")
    ax.invert_yaxis()
    ax.set_xlabel("Number of labelled damage boxes")
    ax.set_title("Class balance: longitudinal cracks dominate, potholes are rare")
    fig.tight_layout(); fig.savefig(FIG / "class_balance.png", dpi=150); plt.close(fig)

    # 2. Box size by class
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.boxplot([df[df["class"] == c].area_pct for c in order], tick_labels=[c.replace(" ", "\n") for c in order],
               showfliers=False, patch_artist=True,
               boxprops=dict(facecolor="#dfe7f2"), medianprops=dict(color="#1a1a1a"))
    ax.set_ylabel("Box area (% of image)")
    ax.set_title("Alligator cracks cover the largest areas")
    fig.tight_layout(); fig.savefig(FIG / "box_size.png", dpi=150); plt.close(fig)

    # 3. Where damage appears in the frame
    fig, ax = plt.subplots(figsize=(5, 5))
    h, _, _ = np.histogram2d(df.y, df.x, bins=24, range=[[0, 1], [0, 1]])
    ax.imshow(h, cmap="magma", extent=[0, 1, 1, 0])
    ax.set_title("Where damage sits in the photo")
    ax.set_xlabel("x (left to right)"); ax.set_ylabel("y (top to bottom)")
    fig.tight_layout(); fig.savefig(FIG / "location_heatmap.png", dpi=150); plt.close(fig)

    # 4. Sample grid with ground-truth boxes
    random.seed(7)
    picks = []
    for c in range(4):
        cand = df[df.class_id == c].image.unique().tolist()
        picks += random.sample(cand, 2)
    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, stem in zip(axes.T.flatten(), picks):
        split = df[df.image == stem].split.iloc[0]
        img = cv2.imread(str(DATA / "images" / split / f"{stem}.jpg"))
        H, W = img.shape[:2]
        for _, r in df[df.image == stem].iterrows():
            x1, y1 = int((r.x - r.w / 2) * W), int((r.y - r.h / 2) * H)
            x2, y2 = int((r.x + r.w / 2) * W), int((r.y + r.h / 2) * H)
            cv2.rectangle(img, (x1, y1), (x2, y2), BGR[r.class_id], 3)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)); ax.axis("off")
    handles = [plt.Line2D([0], [0], color=COLORS[i], lw=4, label=NAMES[i]) for i in range(4)]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=12)
    fig.suptitle("Sample RDD2022 images with ground-truth damage boxes", fontsize=14)
    fig.tight_layout(rect=[0, 0.05, 1, 0.96]); fig.savefig(FIG / "sample_grid.png", dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
