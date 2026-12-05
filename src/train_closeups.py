"""
Experiment 3 - fine-tune YOLO11n on RDD2022 + close-up potholes, and compare before/after.

Starts from the YOLO11n already trained on RDD2022 (models/yolo11n_best.pt) and keeps training it on the
combined dataset built by src/add_closeup_potholes.py. Then evaluates BOTH the old and the new model on:
  1. the RDD2022 test photos (396)   - did we keep the old skill?
  2. the close-up test photos (249)  - did we learn the new skill?

Usage (from project root):
    python src/add_closeup_potholes.py
    python src/train_closeups.py --epochs 12            # add --device 0 on a GPU
    python src/train_closeups.py --eval-only            # just re-run the comparison
"""
import argparse
import json
import shutil
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]
RDD_YAML = ROOT / "data" / "rdd2022_yolo" / "dataset.yaml"
COMBO_YAML = ROOT / "data" / "rdd_plus_closeups" / "dataset.yaml"
CLOSE_YAML = ROOT / "data" / "closeup_test" / "dataset.yaml"
OLD = ROOT / "models" / "yolo11n_best.pt"
NEW = ROOT / "models" / "yolo11n_closeups_best.pt"
RUN = ROOT / "runs" / "yolo11n_closeups"


def evaluate(weights, yaml, device):
    m = YOLO(str(weights)).val(data=str(yaml), imgsz=416, device=device, split="val", plots=False, verbose=False)
    ap = dict(zip([int(i) for i in m.box.ap_class_index], [float(v) for v in m.box.ap50]))
    return {"mAP50": float(m.box.map50), "mAP50_95": float(m.box.map), "precision": float(m.box.mp),
            "recall": float(m.box.mr), "pothole_mAP50": ap.get(3, 0.0),
            "per_class_mAP50": {YOLO(str(weights)).names[k]: v for k, v in ap.items()}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--device", default="cpu")
    p.add_argument("--eval-only", action="store_true")
    a = p.parse_args()

    minutes = None
    if not a.eval_only:
        t0 = time.time()
        YOLO(str(OLD)).train(data=str(COMBO_YAML), epochs=a.epochs, imgsz=416, batch=16, device=a.device,
                             workers=2, project=str(ROOT / "runs"), name="yolo11n_closeups", exist_ok=True,
                             seed=42, plots=True, verbose=False)
        minutes = round((time.time() - t0) / 60, 1)
        shutil.copy(RUN / "weights" / "best.pt", NEW)
        shutil.copy(RUN / "results.csv", ROOT / "results" / "training_yolo11n_closeups.csv")

    out = {
        "description": "YOLO11n fine-tuned on RDD2022 + 994 close-up pothole photos (Gala et al., 2020)",
        "epochs": a.epochs, "train_minutes": minutes,
        "before": {"rdd_test": evaluate(OLD, RDD_YAML, a.device), "closeup_test": evaluate(OLD, CLOSE_YAML, a.device)},
        "after": {"rdd_test": evaluate(NEW, RDD_YAML, a.device), "closeup_test": evaluate(NEW, CLOSE_YAML, a.device)},
    }
    (ROOT / "results" / "closeup_experiment.json").write_text(json.dumps(out, indent=2))
    # the dashboard reads detection_<model>.json
    det = {"model": "yolo11n_closeups", "epochs": a.epochs, "train_minutes": minutes,
           **{k: v for k, v in out["after"]["rdd_test"].items()},
           "closeup_test_mAP50": out["after"]["closeup_test"]["mAP50"],
           "params_millions": round(sum(x.numel() for x in YOLO(str(NEW)).model.parameters()) / 1e6, 2)}
    (ROOT / "results" / "detection_yolo11n_closeups.json").write_text(json.dumps(det, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
