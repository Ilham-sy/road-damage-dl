"""
Experiment 3 - fixing domain shift.

The RDD2022 photos are taken from a motorbike, so potholes in them are tiny (median 0.2% of the photo).
Close-up photos of potholes were therefore missed. This script builds a combined dataset:

  RDD2022 China MotorBike (4 classes, unchanged)
+ Pothole Dataset (Gala et al., IVCNZ 2020): 1,243 web photos of potholes, mostly close-up,
  YOLO format, one class -> relabelled as class 3 (Pothole). Split 80/20 with seed 42.

Output: data/rdd_plus_closeups/{images,labels}/{train,val}, dataset.yaml
        data/closeup_test/{images,labels}/val  (only the held-out close-up photos, for testing)

Usage (from project root):
    python src/add_closeup_potholes.py
"""
import random
import shutil
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
URL = "https://github.com/jaygala24/pothole-detection/releases/download/v1.0.0/Pothole.Dataset.IVCNZ.zip"
RAW = ROOT / "data" / "pothole_raw"
RDD = ROOT / "data" / "rdd2022_yolo"
OUT = ROOT / "data" / "rdd_plus_closeups"
TEST = ROOT / "data" / "closeup_test"


def main():
    if not (RAW / "Pothole Dataset").exists():
        RAW.mkdir(parents=True, exist_ok=True)
        zpath = RAW / "pothole.zip"
        if not zpath.exists():
            print("Downloading close-up pothole dataset (~170 MB)...")
            urllib.request.urlretrieve(URL, zpath)
        zipfile.ZipFile(zpath).extractall(RAW)
    src = RAW / "Pothole Dataset"

    for d in (OUT, TEST):
        if d.exists():
            shutil.rmtree(d)
    for split in ("train", "val"):
        (OUT / "images" / split).mkdir(parents=True)
        (OUT / "labels" / split).mkdir(parents=True)
    (TEST / "images" / "val").mkdir(parents=True)
    (TEST / "labels" / "val").mkdir(parents=True)

    # 1. RDD2022 as it is
    for split in ("train", "val"):
        for img in (RDD / "images" / split).glob("*.jpg"):
            shutil.copy(img, OUT / "images" / split / img.name)
            lab = RDD / "labels" / split / f"{img.stem}.txt"
            shutil.copy(lab, OUT / "labels" / split / lab.name)

    # 2. Close-up potholes, class 0 -> 3, 80/20 split
    imgs = sorted(src.glob("*.jpg"), key=lambda p: int(p.stem.split("-")[1]))
    random.Random(42).shuffle(imgs)
    n_val = round(len(imgs) * 0.2)
    for i, img in enumerate(imgs):
        split = "val" if i < n_val else "train"
        lines = [l.split() for l in (src / f"{img.stem}.txt").read_text().splitlines() if l.strip()]
        text = "\n".join(" ".join(["3"] + l[1:]) for l in lines) + "\n"
        name = f"closeup_{img.stem}"
        shutil.copy(img, OUT / "images" / split / f"{name}.jpg")
        (OUT / "labels" / split / f"{name}.txt").write_text(text)
        if split == "val":
            shutil.copy(img, TEST / "images" / "val" / f"{name}.jpg")
            (TEST / "labels" / "val" / f"{name}.txt").write_text(text)

    names = "names:\n  0: Longitudinal crack (D00)\n  1: Transverse crack (D10)\n  2: Alligator crack (D20)\n  3: Pothole (D40)\n"
    (OUT / "dataset.yaml").write_text(f"path: {OUT.as_posix()}\ntrain: images/train\nval: images/val\n{names}")
    (TEST / "dataset.yaml").write_text(f"path: {TEST.as_posix()}\ntrain: images/val\nval: images/val\n{names}")
    print(f"close-up photos: {len(imgs) - n_val} train, {n_val} test")
    print(f"combined: {len(list((OUT / 'images' / 'train').glob('*')))} train, "
          f"{len(list((OUT / 'images' / 'val').glob('*')))} val images")


if __name__ == "__main__":
    main()
