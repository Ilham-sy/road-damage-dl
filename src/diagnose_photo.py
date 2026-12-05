"""Diagnose why the dashboard finds (or misses) damage on a user photo.

Usage:
    py src/diagnose_photo.py PATH/TO/PHOTO.jpg [--pothole-box x1 y1 x2 y2] [--out DIR]

Reproduces the ORIGINAL dashboard pipeline (Image.open, no EXIF fix, RGB->BGR numpy,
imgsz=416, iou=0.5, cpu) and then tries lower confidence, EXIF rotation and
"close-up mode" (photo pasted in the middle of a bigger grey canvas).
Nothing here retrains the model or touches the dashboard.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageOps
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
CLASSES = ["Longitudinal crack", "Transverse crack", "Alligator crack", "Pothole"]
COLORS = ["#2a78d6", "#eb6834", "#9b59b6", "#e02424"]
CONFS = [0.25, 0.10, 0.05]
SCALES = [2.5, 4.0]
ORIENT_TAG = 274
ORIENT_NAMES = {1: "normal", 2: "mirrored", 3: "rotated 180", 4: "flipped vertical",
                5: "mirrored + 90 CCW", 6: "rotated 90 CW", 7: "mirrored + 90 CW", 8: "rotated 90 CCW"}


def photo_info(img):
    orient = img.getexif().get(ORIENT_TAG)
    print(f"  size        : {img.width} x {img.height} px")
    print(f"  colour mode : {img.mode}")
    print(f"  file format : {img.format}")
    if orient is None:
        print("  EXIF rotation tag: none (no orientation info in the file)")
    else:
        print(f"  EXIF rotation tag: {orient} = {ORIENT_NAMES.get(orient, '?')}"
              + ("" if orient == 1 else "  <-- the dashboard IGNORES this, so it sees the photo turned"))
    return orient


def predict(model, img, conf):
    """Exactly what the original dashboard's detect() did."""
    bgr = np.array(img.convert("RGB"))[..., ::-1]
    r = model.predict(bgr, imgsz=416, conf=conf, iou=0.5, device="cpu", verbose=False)[0]
    return [(CLASSES[int(c)], s, b) for b, c, s in
            zip(r.boxes.xyxy.tolist(), r.boxes.cls.tolist(), r.boxes.conf.tolist())]


def report(name, dets, canvas, photo_area):
    W, H = canvas.size
    print(f"\n[{name}]  {len(dets)} detection(s)")
    for cls, s, (x1, y1, x2, y2) in sorted(dets, key=lambda d: -d[1]):
        a = (x2 - x1) * (y2 - y1)
        extra = "" if W * H == photo_area else f" = {100 * a / photo_area:5.1f}% of the original photo"
        print(f"   {cls:<18} conf {s:5.1%}   box {100 * a / (W * H):5.1f}% of the image fed to the model{extra}")


def annotate(img, dets, path):
    im = img.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    lw = max(2, im.width // 250)
    for cls, s, (x1, y1, x2, y2) in dets:
        col = COLORS[CLASSES.index(cls)]
        d.rectangle([x1, y1, x2, y2], outline=col, width=lw)
        d.text((x1 + lw, max(0, y1 - 12)), f"{cls} {s:.0%}", fill=col)
    if not dets:
        d.text((10, 10), "NO DETECTIONS", fill="red")
    im.save(path, quality=90)


def close_up(img, scale):
    W, H = img.size
    canvas = Image.new("RGB", (round(W * scale), round(H * scale)), (114, 114, 114))
    canvas.paste(img.convert("RGB"), ((canvas.width - W) // 2, (canvas.height - H) // 2))
    return canvas


def compare_with_training(pothole_pct):
    ann = pd.read_csv(ROOT / "results" / "annotations.csv")
    p = ann[ann.class_id == 3].area_pct
    print(f"\nTraining potholes (class_id 3): {len(p)} boxes")
    print(f"  median {p.median():.2f}%   mean {p.mean():.2f}%   90th pct {p.quantile(.9):.2f}%   "
          f"99th pct {p.quantile(.99):.2f}%   largest {p.max():.2f}%")
    if pothole_pct is not None:
        bigger = (p >= pothole_pct).mean()
        print(f"  YOUR pothole box: ~{pothole_pct:.1f}% of the photo  ->  "
              f"{pothole_pct / p.median():.0f}x the median training pothole; "
              f"{bigger:.1%} of training potholes are this big or bigger")
        for s in SCALES:
            print(f"  after {s}x close-up padding it becomes ~{pothole_pct / s ** 2:.2f}% of the image")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("photo")
    ap.add_argument("--pothole-box", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                    help="rough pothole box in pixels of the EXIF-corrected photo (for step 5)")
    ap.add_argument("--model", default=str(ROOT / "models" / "yolo11n_best.pt"))
    ap.add_argument("--out", default=str(ROOT), help="folder for diagnose_*.jpg")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    print(f"=== 1. Photo: {a.photo}")
    raw = Image.open(a.photo)                 # what the original dashboard did
    orient = photo_info(raw)
    rotated = ImageOps.exif_transpose(raw)
    print(f"  as the dashboard loads it : {raw.width} x {raw.height}")
    print(f"  after exif_transpose      : {rotated.width} x {rotated.height}"
          + ("  (same picture)" if orient in (None, 1) else "  (DIFFERENT orientation)"))
    raw.convert("RGB").save(out / "diagnose_raw.jpg", quality=90)
    rotated.convert("RGB").save(out / "diagnose_rotated.jpg", quality=90)

    model = YOLO(a.model)
    photo_area = raw.width * raw.height
    found = []

    print("\n=== 2. Original dashboard pipeline (no EXIF fix, imgsz=416, iou=0.5)")
    for c in CONFS:
        dets = predict(model, raw, c)
        report(f"raw photo, conf {c:.2f}", dets, raw, photo_area)
        annotate(raw, dets, out / f"diagnose_conf{int(c * 100):03d}.jpg")
        found += [(f"raw conf {c:.2f}", d) for d in dets]
    if orient not in (None, 1):
        for c in CONFS:
            dets = predict(model, rotated, c)
            report(f"EXIF-rotated photo, conf {c:.2f}", dets, rotated, photo_area)
            annotate(rotated, dets, out / f"diagnose_rotated_conf{int(c * 100):03d}.jpg")
            found += [(f"rotated conf {c:.2f}", d) for d in dets]

    print("\n=== 3. Close-up mode (photo pasted in the middle of a grey 114 canvas)")
    for s in SCALES:
        canvas = close_up(rotated, s)
        for c in CONFS:
            dets = predict(model, canvas, c)
            report(f"close-up {s}x, conf {c:.2f}", dets, canvas, photo_area)
            annotate(canvas, dets, out / f"diagnose_closeup{s:g}x_conf{int(c * 100):03d}.jpg")
            found += [(f"close-up {s}x conf {c:.2f}", d) for d in dets]

    print("\n=== 5. Pothole size vs training data")
    pct = None
    if a.pothole_box:
        x1, y1, x2, y2 = a.pothole_box
        pct = 100 * (x2 - x1) * (y2 - y1) / (rotated.width * rotated.height)
        print(f"  using the box you gave: {pct:.1f}% of the photo")
    compare_with_training(pct)

    pots = [(t, d) for t, d in found if d[0] == "Pothole"]
    print("\n=== Pothole detections across all tests")
    if not pots:
        print("  none - the model never called anything a pothole")
    for t, (cls, s, _) in sorted(pots, key=lambda x: -x[1][1]):
        print(f"  {t:<26} {s:.1%}")
    print(f"\nAnnotated images saved in {out}")


if __name__ == "__main__":
    main()
