"""Video SIMULEE de survol (type drone) : une mosaique d'images de TEST (jamais vues a l'entrainement) sur laquelle une camera
virtuelle se deplace. On connait la verite terrain -> on peut comparer le comptage du suivi avec le vrai nombre de lesions.
Usage : python scripts\\make_video_sim.py   ->   videos\\simulation_drone.mp4  +  videos\\simulation_drone_verite.json
"""
import csv, json, random
from pathlib import Path
import cv2, numpy as np, yaml

M = Path(r"D:\projet_olv\data\merged_v1"); OUT = Path(r"D:\projet_olv\videos"); OUT.mkdir(exist_ok=True)
names = yaml.safe_load(open(M / "data.yaml", encoding="utf-8"))["names"]
rng = random.Random(3)
files = [r["file"] for r in csv.DictReader(open(M / "manifest.csv", encoding="utf-8"))
         if r["split"] == "test" and r["source"] in ("prof_arina", "tfg")]
rng.shuffle(files)
COLS, ROWS, CW, CH = 6, 4, 480, 360
canvas = np.full((ROWS * CH, COLS * CW, 3), (40, 70, 40), np.uint8)
counts, k = {}, 0
for f in files:
    if k >= COLS * ROWS: break
    im = cv2.imread(str(M / "images" / "test" / f)); lab = M / "labels" / "test" / (Path(f).stem + ".txt")
    if im is None or not lab.exists(): continue
    L = [l.split() for l in lab.read_text().strip().splitlines() if l.strip()]
    if not L: continue
    h, w = im.shape[:2]; s = min(CW / w, CH / h); nw, nh = int(w * s), int(h * s)
    r, c = divmod(k, COLS); x0, y0 = c * CW + (CW - nw) // 2, r * CH + (CH - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    for l in L: counts[names[int(l[0])]] = counts.get(names[int(l[0])], 0) + 1
    k += 1
Wc, Hc, STEP = 1280, 720, 6
H, W = canvas.shape[:2]
path = []
for i, y in enumerate((0, H - Hc)):
    xs = list(range(0, W - Wc + 1, STEP)); xs = xs if i % 2 == 0 else xs[::-1]
    path += [(x, y) for x in xs]
    if i == 0: path += [(xs[-1], yy) for yy in range(0, H - Hc + 1, STEP)]
vw = cv2.VideoWriter(str(OUT / "simulation_drone.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (Wc, Hc))
for x, y in path:
    vw.write(cv2.GaussianBlur(canvas[y:y + Hc, x:x + Wc], (3, 3), 0))
vw.release()
json.dump({"images": k, "lesions_vraies": counts}, open(OUT / "simulation_drone_verite.json", "w"), indent=1)
print(len(path), "images video (", round(len(path) / 30), "s ), verite :", counts)
