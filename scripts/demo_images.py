"""Demo pour la soutenance : detections du modele sur des images de TEST (jamais vues a l'entrainement).
Usage : python scripts\\demo_images.py [poids] [nombre]
Sortie : reports\\demo_images\\*.jpg + reports\\demo_images_planche.png (a mettre dans les diapositives)
"""
import os, sys, csv, random
os.environ["PIN_MEMORY"] = "False"
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

MERGED = Path(r"D:\projet_olv\data\merged_v1"); OUT = Path(r"D:\projet_olv\reports"); (OUT / "demo_images").mkdir(parents=True, exist_ok=True)
w = sys.argv[1] if len(sys.argv) > 1 else r"D:\projet_olv\runs\yolo11s_v1\weights\best.pt"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 12
files = [r["file"] for r in csv.DictReader(open(MERGED / "manifest.csv", encoding="utf-8"))
         if r["split"] == "test" and r["source"] in ("prof_arina", "tfg")]
random.seed(1); files = random.sample(files, min(n, len(files)))
model = YOLO(w); tiles = []
for f in files:
    r = model.predict(str(MERGED / "images" / "test" / f), conf=0.35, imgsz=640, device=0, verbose=False)[0]
    im = r.plot(); cv2.imwrite(str(OUT / "demo_images" / f), im); tiles.append(cv2.resize(im, (480, 360)))
while len(tiles) % 4: tiles.append(np.zeros((360, 480, 3), np.uint8))
cv2.imwrite(str(OUT / "demo_images_planche.png"), np.vstack([np.hstack(tiles[i:i+4]) for i in range(0, len(tiles), 4)]))
print("ecrit :", OUT / "demo_images_planche.png")
