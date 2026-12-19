"""Liste les erreurs les plus confiantes du modele sur les images a vraies boites.
Usage : python scripts\\top_errors.py runs\\yolo11s_v1\\weights\\best.pt [val|test] [conf]
Sorties (dans D:\\projet_olv\\reports) : errors_<split>.csv + montages errors_<split>_{FP,FN,CONF}_N.png
  vert = etiquette (verite), rouge = prediction du modele
FP   = le modele detecte quelque chose sans etiquette (lesion non annotee OU vraie erreur)
FN   = etiquette ratee par le modele
CONF = bonne boite mais mauvaise classe
"""
import os, sys, csv
os.environ["PIN_MEMORY"] = "False"
from pathlib import Path
import cv2, numpy as np
from ultralytics import YOLO

MERGED = Path(r"D:\projet_olv\data\merged_v1")
OUT = Path(r"D:\projet_olv\reports"); OUT.mkdir(exist_ok=True)
weights = sys.argv[1] if len(sys.argv) > 1 else r"D:\projet_olv\runs\yolo11s_v1\weights\best.pt"
split = sys.argv[2] if len(sys.argv) > 2 else "val"
CONF = float(sys.argv[3]) if len(sys.argv) > 3 else 0.25
NAMES = ["peacock_spot", "aculus", "anthracnose", "black_scale", "psyllid", "tuberculosis", "olive_fly"]

def iou(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / u if u > 0 else 0

def read_gt(lbl, w, h):
    out = []
    if lbl.exists():
        for ln in lbl.read_text().split("\n"):
            p = ln.split()
            if len(p) >= 5:
                c, cx, cy, bw, bh = int(p[0]), *map(float, p[1:5])
                out.append((c, [(cx-bw/2)*w, (cy-bh/2)*h, (cx+bw/2)*w, (cy+bh/2)*h]))
    return out

files = [r["file"] for r in csv.DictReader(open(MERGED / "manifest.csv", encoding="utf-8"))
         if r["split"] == split and r["source"] in ("prof_arina", "tfg")]
model = YOLO(weights)
rows = []
for f in files:
    img_p = MERGED / "images" / split / f
    img = cv2.imread(str(img_p))
    if img is None: continue
    h, w = img.shape[:2]
    gts = read_gt(MERGED / "labels" / split / (Path(f).stem + ".txt"), w, h)
    res = model.predict(str(img_p), conf=CONF, imgsz=640, device=0, verbose=False)[0]
    preds = sorted([(float(b.conf), int(b.cls), b.xyxy[0].tolist()) for b in res.boxes], key=lambda t: -t[0])
    used = set()
    for cf, pc, pb in preds:
        best, bi = 0, -1
        for i, (gc, gb) in enumerate(gts):
            if i in used: continue
            v = iou(pb, gb)
            if v > best: best, bi = v, i
        if best >= 0.5:
            used.add(bi)
            kind = "TP" if gts[bi][0] == pc else "CONF"
            rows.append(dict(file=f, kind=kind, pred=NAMES[pc], gt=NAMES[gts[bi][0]], conf=round(cf, 3), iou=round(best, 2)))
        else:
            rows.append(dict(file=f, kind="FP", pred=NAMES[pc], gt="", conf=round(cf, 3), iou=round(best, 2)))
    for i, (gc, gb) in enumerate(gts):
        if i not in used:
            rows.append(dict(file=f, kind="FN", pred="", gt=NAMES[gc], conf=0, iou=0))

with open(OUT / f"errors_{split}.csv", "w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=rows[0].keys()); wr.writeheader(); wr.writerows(rows)

print(f"\n{len(files)} images, seuil de confiance {CONF}")
print(f"{'classe':14s} {'TP':>5s} {'FP':>5s} {'FN':>5s} {'CONF(pred ici, vrai ailleurs)':>30s}")
for n in NAMES:
    tp = sum(r['kind'] == 'TP' and r['pred'] == n for r in rows)
    fp = sum(r['kind'] == 'FP' and r['pred'] == n for r in rows)
    fn = sum(r['kind'] == 'FN' and r['gt'] == n for r in rows)
    cf = sum(r['kind'] == 'CONF' and r['pred'] == n for r in rows)
    print(f"{n:14s} {tp:5d} {fp:5d} {fn:5d} {cf:30d}")

def montage(kind, key, name):
    sel = sorted([r for r in rows if r["kind"] == kind], key=key)
    seen, picks = set(), []
    for r in sel:
        if r["file"] not in seen:
            seen.add(r["file"]); picks.append(r)
        if len(picks) == 24: break
    for part in range(0, len(picks), 12):
        tiles = []
        for r in picks[part:part+12]:
            im = cv2.imread(str(MERGED / "images" / split / r["file"])); h, w = im.shape[:2]
            for c, b in read_gt(MERGED / "labels" / split / (Path(r["file"]).stem + ".txt"), w, h):
                cv2.rectangle(im, tuple(map(int, b[:2])), tuple(map(int, b[2:])), (0, 200, 0), max(2, w // 300))
                cv2.putText(im, NAMES[c], (int(b[0]), int(b[1]) + 22), 0, max(0.6, w / 900), (0, 200, 0), 2)
            res = model.predict(str(MERGED / "images" / split / r["file"]), conf=CONF, imgsz=640, device=0, verbose=False)[0]
            for b in res.boxes:
                x = b.xyxy[0].tolist()
                cv2.rectangle(im, tuple(map(int, x[:2])), tuple(map(int, x[2:])), (0, 0, 255), max(2, w // 300))
                cv2.putText(im, f"{NAMES[int(b.cls)]} {float(b.conf):.2f}", (int(x[0]), int(x[3]) - 6), 0, max(0.6, w / 900), (0, 0, 255), 2)
            tiles.append(cv2.resize(im, (480, 360)))
        while len(tiles) % 4: tiles.append(np.zeros((360, 480, 3), np.uint8))
        grid = np.vstack([np.hstack(tiles[i:i+4]) for i in range(0, len(tiles), 4)])
        out = OUT / f"errors_{split}_{name}_{part//12+1}.png"
        cv2.imwrite(str(out), grid); print("ecrit", out)

montage("FP", lambda r: -r["conf"], "FP")      # detections les plus confiantes sans etiquette
montage("CONF", lambda r: -r["conf"], "CONF")  # mauvaise classe les plus confiantes
montage("FN", lambda r: r["file"], "FN")       # etiquettes ratees
