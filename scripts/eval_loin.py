"""Test 'vue lointaine' : on RAPETISSE les images (simule l'altitude d'un drone) et on compare des modeles.
Usage : python scripts\\eval_loin.py val 0.35 runs\\cmp_yolo11n\\weights\\best.pt runs\\yolo11n_loin\\weights\\best.pt
  arg1 = val|test ; arg2 = facteur de reduction (0.35 = lesions ~3x plus petites) ; ensuite : les poids a comparer.
Chaque modele est evalue a imgsz 640 ET 960. Resultat : reports\\eval_loin_<split>_<facteur>.csv
"""
import os, sys, csv, random
os.environ["PIN_MEMORY"] = "False"
from pathlib import Path
import cv2, numpy as np, yaml
from ultralytics import YOLO

M = Path(r"D:\projet_olv\data\merged_v1"); D = Path(r"D:\projet_olv\data\loin_eval")
split, S, weights = sys.argv[1], float(sys.argv[2]), sys.argv[3:]
(D / "images" / split).mkdir(parents=True, exist_ok=True); (D / "labels" / split).mkdir(parents=True, exist_ok=True)
for p in list((D / "images" / split).glob("*")) + list((D / "labels" / split).glob("*")): p.unlink()
rng = random.Random(0); N = 640
files = [r["file"] for r in csv.DictReader(open(M / "manifest.csv", encoding="utf-8"))
         if r["split"] == split and r["source"] in ("prof_arina", "tfg")]
for f in files:
    im = cv2.imread(str(M / "images" / split / f))
    if im is None: continue
    h, w = im.shape[:2]; lab = M / "labels" / split / (Path(f).stem + ".txt")
    L = [l.split()[:5] for l in lab.read_text().strip().splitlines()] if lab.exists() else []
    sc = S * N / max(h, w); nh, nw = max(8, int(h * sc)), max(8, int(w * sc))
    canvas = np.full((N, N, 3), 114, np.uint8)
    x0, y0 = rng.randint(0, N - nw), rng.randint(0, N - nh)
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    out = []
    for c, cx, cy, bw, bh in L:
        cx, cy, bw, bh = map(float, (cx, cy, bw, bh))
        out.append(f"{c} {(x0 + cx * nw) / N:.6f} {(y0 + cy * nh) / N:.6f} {bw * nw / N:.6f} {bh * nh / N:.6f}")
    cv2.imwrite(str(D / "images" / split / (Path(f).stem + ".jpg")), canvas)
    (D / "labels" / split / (Path(f).stem + ".txt")).write_text("\n".join(out))
names = yaml.safe_load(open(M / "data.yaml", encoding="utf-8"))["names"]
yml = D / "data.yaml"
yaml.safe_dump({"path": str(D), "train": f"images/{split}", "val": f"images/{split}", "test": f"images/{split}", "names": names}, open(yml, "w"))
print(len(files), "images rapetissees, facteur", S)
rows = []
for w in weights:
    for sz in (640, 960):
        m = YOLO(w).val(data=str(yml), split=split if split == "test" else "val", imgsz=sz, batch=8, device=0, workers=0, plots=False, verbose=False)
        rows.append([w.split("\\")[-3] if "\\" in w else w, sz, round(m.box.map50, 3), round(m.box.map, 3)])
        print(rows[-1])
out = Path(r"D:\projet_olv\reports") / f"eval_loin_{split}_{S}.csv"
csv.writer(open(out, "w", newline="")).writerows([["modele", "imgsz", "mAP50", "mAP50-95"]] + rows)
print("ecrit :", out)
