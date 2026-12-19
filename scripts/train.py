import os
os.environ["PIN_MEMORY"] = "False"      # contourne l'erreur CUDA "resource already mapped"
import sys
from ultralytics import YOLO

# Usage : python scripts\train.py test|full [v1|v2]
if __name__ == "__main__":              # obligatoire sous Windows
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    ver = sys.argv[2] if len(sys.argv) > 2 else "v1"
    if mode == "test":
        model, epochs, name = "yolo11n.pt", 3, f"test_rapide_{ver}"
    else:
        model, epochs, name = "yolo11s.pt", 100, f"yolo11s_{ver}"

    YOLO(model).train(
        data=rf"D:\projet_olv\data\merged_{ver}\data.yaml",
        epochs=epochs, patience=20, imgsz=640, batch=8, device=0, seed=42,
        optimizer="AdamW", lr0=0.001,
        workers=0,
        project=r"D:\projet_olv\runs", name=name,
    )
