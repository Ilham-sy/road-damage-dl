"""Step 4 - copy best detector weights and training curves to where the dashboard reads them."""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
(ROOT / "models").mkdir(exist_ok=True)
for m in ["yolo11n", "yolov8n"]:
    run = ROOT / "runs" / m
    if (run / "weights" / "best.pt").exists():
        shutil.copy(run / "weights" / "best.pt", ROOT / "models" / f"{m}_best.pt")
        shutil.copy(run / "results.csv", ROOT / "results" / f"training_{m}.csv")
        for f in ["confusion_matrix_normalized.png", "BoxPR_curve.png", "results.png", "val_batch0_pred.jpg"]:
            if (run / f).exists():
                shutil.copy(run / f, ROOT / "figures" / f"{m}_{f}")
        print("collected", m)
