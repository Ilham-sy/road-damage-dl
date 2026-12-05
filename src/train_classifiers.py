"""
Step 3b - "Which algorithm classifies road damage best?"

Every labelled damage box is cropped out of its photo (letter-boxed to a square so
the crack's shape is kept) and the task becomes: given a patch, name the damage type.

Models compared (same train/val split as the detector):
  Classical ML on hand-made features (HOG texture + colour histogram)
    1. Logistic Regression
    2. K-Nearest Neighbours
    3. Random Forest
    4. Gradient Boosting (HistGradientBoosting)
    5. Support Vector Machine (RBF kernel)
  Deep learning on raw pixels
    6. CNN trained from scratch (PyTorch)
    7. Transfer learning: YOLO11n-cls pretrained on ImageNet, fine-tuned

Outputs: results/classification.json, figures/model_comparison.png,
         figures/confusion_<best>.png, models/ (saved best models)
"""
import json
import shutil
import time
from pathlib import Path

import cv2
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from skimage.feature import hog
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, classification_report
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "rdd2022_yolo"
RES, FIG, MOD = ROOT / "results", ROOT / "figures", ROOT / "models"
for d in (RES, FIG, MOD):
    d.mkdir(exist_ok=True)
CLASSES = ["Longitudinal crack", "Transverse crack", "Alligator crack", "Pothole"]
SIZE = 64
SEED = 42
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.set_num_threads(2)


# ---------------------------------------------------------------- crops
def letterbox(crop, size=SIZE):
    h, w = crop.shape[:2]
    s = size / max(h, w)
    crop = cv2.resize(crop, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    out = np.full((size, size, 3), 114, np.uint8)
    y0, x0 = (size - crop.shape[0]) // 2, (size - crop.shape[1]) // 2
    out[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    return out


def build_crops():
    ann = pd.read_csv(RES / "annotations.csv")
    X, y, split = [], [], []
    cache = {}
    for r in ann.itertuples():
        key = (r.split, r.image)
        if key not in cache:
            cache.clear()
            cache[key] = cv2.imread(str(DATA / "images" / r.split / f"{r.image}.jpg"))
        img = cache[key]
        H, W = img.shape[:2]
        pad = 0.1
        x1 = int(max(0, (r.x - r.w / 2 * (1 + pad)) * W)); x2 = int(min(W, (r.x + r.w / 2 * (1 + pad)) * W))
        y1 = int(max(0, (r.y - r.h / 2 * (1 + pad)) * H)); y2 = int(min(H, (r.y + r.h / 2 * (1 + pad)) * H))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        X.append(letterbox(img[y1:y2, x1:x2]))
        y.append(r.class_id)
        split.append(r.split)
    return np.stack(X), np.array(y), np.array(split)


def features(imgs):
    out = []
    for im in imgs:
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        h = hog(g, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2), feature_vector=True)
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        ch = np.concatenate([np.histogram(hsv[..., i], bins=16, range=(0, 256))[0] for i in range(3)]) / (SIZE * SIZE)
        out.append(np.concatenate([h, ch]))
    return np.array(out, dtype=np.float32)


def score(name, family, y_true, y_pred, seconds):
    return {
        "model": name, "family": family,
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro")), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted")), 4),
        "per_class_f1": {c: round(float(v), 4) for c, v in zip(CLASSES, f1_score(y_true, y_pred, average=None, labels=range(4)))},
        "train_seconds": round(seconds, 1),
        "confusion": confusion_matrix(y_true, y_pred, labels=range(4)).tolist(),
    }


# ---------------------------------------------------------------- CNN
class SmallCNN(nn.Module):
    def __init__(self, n=4):
        super().__init__()
        def block(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(block(3, 32), block(32, 64), block(64, 128), nn.AdaptiveAvgPool2d(1))
        self.h = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, n))

    def forward(self, x):
        return self.h(self.f(x))


def to_tensor(imgs):
    x = torch.tensor(imgs[..., ::-1].copy()).permute(0, 3, 1, 2).float() / 255.0
    return (x - 0.5) / 0.25


def train_cnn(Xtr, ytr, Xva, yva, epochs=30):
    model = SmallCNN()
    xtr, xva = to_tensor(Xtr), to_tensor(Xva)
    ttr = torch.tensor(ytr)
    counts = np.bincount(ytr, minlength=4)
    w = torch.tensor((counts.sum() / (4 * counts)), dtype=torch.float32)  # class weights for imbalance
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=epochs * ((len(xtr) + 63) // 64))
    lossf = nn.CrossEntropyLoss(weight=w, label_smoothing=0.05)
    history = []
    best, best_state = -1, None
    for ep in range(epochs):
        model.train()
        idx = torch.randperm(len(xtr))
        for i in range(0, len(idx), 64):
            b = idx[i:i + 64]
            xb = xtr[b]
            # light augmentation: random flips + brightness jitter
            if np.random.rand() < 0.5:
                xb = xb.flip(3)
            if np.random.rand() < 0.5:
                xb = xb.flip(2)
            xb = xb + 0.2 * (torch.rand(len(xb), 1, 1, 1) - 0.5)
            loss = lossf(model(xb), ttr[b])
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        model.eval()
        with torch.no_grad():
            pred = model(xva).argmax(1).numpy()
        f1 = f1_score(yva, pred, average="macro")
        acc = accuracy_score(yva, pred)
        history.append({"epoch": ep + 1, "loss": round(float(loss), 4), "val_acc": round(acc, 4), "val_macro_f1": round(f1, 4)})
        print(f"  CNN epoch {ep + 1:2d}  loss {loss:.3f}  val acc {acc:.3f}  macro-F1 {f1:.3f}")
        if f1 > best:
            best, best_state = f1, {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pred = model(xva).argmax(1).numpy()
    return model, pred, history


# ---------------------------------------------------------------- transfer learning
def train_transfer(Xtr, ytr, Xva, yva, epochs=15):
    from ultralytics import YOLO
    root = ROOT / "data" / "crops"
    if root.exists():
        shutil.rmtree(root)
    for split, X, y in (("train", Xtr, ytr), ("val", Xva, yva)):
        for i, (im, c) in enumerate(zip(X, y)):
            d = root / split / CLASSES[c].replace(" ", "_")
            d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{i:05d}.jpg"), im)
    model = YOLO(str(ROOT / "weights" / "yolo11n-cls.pt"))
    model.train(data=str(root), epochs=epochs, imgsz=96, batch=64, device="cpu", workers=2,
                project=str(ROOT / "runs"), name="yolo11n_cls", exist_ok=True, seed=SEED,
                plots=False, verbose=False)
    best = YOLO(str(ROOT / "runs" / "yolo11n_cls" / "weights" / "best.pt"))
    order = [best.names[i] for i in range(len(best.names))]
    remap = {i: CLASSES.index(n.replace("_", " ")) for i, n in enumerate(order)}
    preds = []
    for i in range(0, len(Xva), 128):
        for r in best.predict(list(Xva[i:i + 128]), imgsz=96, device="cpu", verbose=False):
            preds.append(remap[int(r.probs.top1)])
    shutil.copy(ROOT / "runs" / "yolo11n_cls" / "weights" / "best.pt", MOD / "yolo11n_cls_best.pt")
    return np.array(preds)


def main():
    t = time.time()
    X, y, split = build_crops()
    tr, va = split == "train", split == "val"
    Xtr, ytr, Xva, yva = X[tr], y[tr], X[va], y[va]
    print(f"crops: train {len(Xtr)}  val {len(Xva)}  ({time.time() - t:.0f}s)")

    # sample crop grid for the slides
    fig, axes = plt.subplots(4, 8, figsize=(12, 6.4))
    for c in range(4):
        ids = np.where(ytr == c)[0][:8]
        for j, k in enumerate(ids):
            axes[c, j].imshow(cv2.cvtColor(Xtr[k], cv2.COLOR_BGR2RGB)); axes[c, j].axis("off")
        axes[c, 0].set_title(CLASSES[c], loc="left", fontsize=11)
    fig.tight_layout(); fig.savefig(FIG / "crop_examples.png", dpi=120); plt.close(fig)

    Ftr, Fva = features(Xtr), features(Xva)
    print("feature vector length:", Ftr.shape[1])

    classical = {
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, C=0.05, class_weight="balanced")),
        "K-Nearest Neighbours": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7, weights="distance")),
        "Random Forest": RandomForestClassifier(n_estimators=400, class_weight="balanced_subsample", n_jobs=2, random_state=SEED),
        "Gradient Boosting": HistGradientBoostingClassifier(max_iter=100, learning_rate=0.15, max_leaf_nodes=15, early_stopping=False, class_weight="balanced", random_state=SEED),
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=5, gamma="scale", class_weight="balanced", probability=False)),
    }
    results = []
    for name, m in classical.items():
        t = time.time(); m.fit(Ftr, ytr); s = time.time() - t
        pred = m.predict(Fva)
        results.append(score(name, "Classical ML (HOG features)", yva, pred, s))
        print(f"{name:22s} acc {results[-1]['accuracy']:.3f}  macro-F1 {results[-1]['macro_f1']:.3f}  ({s:.0f}s)")
    best_classical = max(results, key=lambda r: r["macro_f1"])["model"]
    joblib.dump(classical[best_classical], MOD / "best_classical.joblib")

    t = time.time()
    cnn, pred, hist = train_cnn(Xtr, ytr, Xva, yva)
    results.append(score("CNN from scratch", "Deep learning", yva, pred, time.time() - t))
    torch.save(cnn.state_dict(), MOD / "small_cnn.pt")
    print(f"CNN acc {results[-1]['accuracy']:.3f}  macro-F1 {results[-1]['macro_f1']:.3f}")

    t = time.time()
    pred = train_transfer(Xtr, ytr, Xva, yva)
    results.append(score("Transfer learning (YOLO11n-cls)", "Deep learning", yva, pred, time.time() - t))
    print(f"Transfer acc {results[-1]['accuracy']:.3f}  macro-F1 {results[-1]['macro_f1']:.3f}")

    results.sort(key=lambda r: -r["macro_f1"])
    out = {"n_train_crops": int(len(Xtr)), "n_val_crops": int(len(Xva)),
           "val_class_counts": {CLASSES[i]: int(v) for i, v in enumerate(np.bincount(yva, minlength=4))},
           "best_classical": best_classical, "cnn_history": hist, "results": results}
    (RES / "classification.json").write_text(json.dumps(out, indent=2))

    # comparison chart
    df = pd.DataFrame(results).sort_values("macro_f1")
    fig, ax = plt.subplots(figsize=(8, 4.5))
    cols = ["#2a78d6" if f == "Deep learning" else "#9aa5b1" for f in df.family]
    ax.barh(df.model, df.macro_f1, color=cols)
    ax.scatter(df.accuracy, df.model, color="#1a1a1a", zorder=3, s=25, label="Accuracy")
    for i, (f1, acc) in enumerate(zip(df.macro_f1, df.accuracy)):
        ax.text(max(f1, acc) + 0.01, i, f"F1 {f1:.2f} | Acc {acc:.2f}", va="center", fontsize=9)
    ax.set_xlim(0, 1.15); ax.set_xlabel("Score on validation crops")
    ax.set_title("Deep learning (blue) vs classical ML (grey): macro-F1 bars, accuracy dots")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(FIG / "model_comparison.png", dpi=150); plt.close(fig)

    best = results[0]
    cm = np.array(best["confusion"])
    cmn = cm / cm.sum(1, keepdims=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    short = ["Longit.", "Transv.", "Alligator", "Pothole"]
    ax.set_xticks(range(4), short); ax.set_yticks(range(4), short)
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{cm[i, j]}\n{cmn[i, j]:.0%}", ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "#1a1a1a", fontsize=9)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion matrix: {best['model']}")
    fig.tight_layout(); fig.savefig(FIG / "confusion_best_classifier.png", dpi=150); plt.close(fig)
    print("Best classifier:", best["model"], "| macro-F1", best["macro_f1"], "| accuracy", best["accuracy"])


if __name__ == "__main__":
    main()
