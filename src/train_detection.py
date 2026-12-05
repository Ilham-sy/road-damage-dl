"""
Step 3a - Train YOLO object-detection models on RDD2022 (China_MotorBike subset).

Compares two deep learning detectors fine-tuned from COCO-pretrained weights:
  * YOLOv8n  (2023)
  * YOLO11n  (2024)

Usage (from project root):
    python src/train_detection.py --model yolo11n --epochs 25
    python src/train_detection.py --model yolov8n --epochs 25
"""
import argparse
import json
import time
from pathlib import Path

from ultralytics import YOLO

ROOT = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="yolo11n", choices=["yolo11n", "yolov8n"])
    p.add_argument("--epochs", type=int, default=25)
    p.add_argument("--imgsz", type=int, default=512)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--fraction", type=float, default=1.0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--resume", action="store_true", help="continue an interrupted run")
    a = p.parse_args()

    last = ROOT / "runs" / a.model / "weights" / "last.pt"
    t0 = time.time()
    if a.resume and last.exists():
        # continue an interrupted run from its last saved epoch
        YOLO(str(last)).train(resume=True)
    else:
        YOLO(str(ROOT / "weights" / f"{a.model}.pt")).train(
            data=str(ROOT / "data" / "rdd2022_yolo" / "dataset.yaml"),
            epochs=a.epochs,
            imgsz=a.imgsz,
            batch=a.batch,
            device=a.device,
            workers=2,
            fraction=a.fraction,
            project=str(ROOT / "runs"),
            name=a.model,
            exist_ok=True,
            seed=42,
            patience=50,
            plots=True,
            verbose=False,
        )
    train_minutes = (time.time() - t0) / 60
    csv = ROOT / "runs" / a.model / "results.csv"
    if csv.exists():  # add up time across resumed sessions (the time column restarts after a resume)
        times = [float(l.split(",")[1]) for l in open(csv).read().strip().split("\n")[1:]]
        train_minutes = sum(t for i, t in enumerate(times) if i + 1 == len(times) or times[i + 1] < t) / 60
        a.epochs = len(times)

    # Final validation with the best weights
    best = YOLO(str(ROOT / "runs" / a.model / "weights" / "best.pt"))
    m = best.val(data=str(ROOT / "data" / "rdd2022_yolo" / "dataset.yaml"),
                 imgsz=a.imgsz, device=a.device, split="val", plots=False, verbose=False)
    names = best.names
    out = {
        "model": a.model,
        "epochs": a.epochs,
        "train_minutes": round(train_minutes, 1),
        "precision": float(m.box.mp),
        "recall": float(m.box.mr),
        "mAP50": float(m.box.map50),
        "mAP50_95": float(m.box.map),
        "per_class_mAP50": {names[i]: float(v) for i, v in zip(m.box.ap_class_index, m.box.ap50)},
        "inference_ms_per_image": float(m.speed["inference"]),
        "params_millions": round(sum(p.numel() for p in best.model.parameters()) / 1e6, 2),
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"detection_{a.model}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
