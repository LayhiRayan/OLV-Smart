#!/usr/bin/env python3
"""Controle visuel des labels : pour chaque classe, 24 images au hasard avec leurs boites.
Usage : python inspect_classes.py D:/projet_olv/data/merged_v1 [seed=1]
Produit classes_check_<classe>.png dans le dossier du dataset fusionne.
But : verifier que ce qui est encadre correspond bien au nom de la classe
(ex. detecter des images de mouches etiquetees 'anthracnose')."""
import csv, random, sys, yaml
from pathlib import Path
from PIL import Image, ImageDraw

root = Path(sys.argv[1])
random.seed(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
names = yaml.safe_load(open(root / "data.yaml", encoding="utf-8"))["names"]
rows = list(csv.DictReader(open(root / "manifest.csv", encoding="utf-8")))
T, COLS, N = 220, 6, 24

for ci, cname in names.items():
    pool = [r for r in rows if cname in r["classes"].split("|")]
    real = [r for r in pool if r["full_image_box"] == "False"]   # vraies boites d'abord
    pick = random.sample(real, min(N, len(real)))
    if len(pick) < N:                                            # completer avec boites pleine image
        rest = [r for r in pool if r not in pick]
        pick += random.sample(rest, min(N - len(pick), len(rest)))
    if not pick:
        continue
    nrow = (len(pick) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * T, nrow * (T + 14) + 22), "white")
    d = ImageDraw.Draw(sheet)
    d.text((4, 4), f"classe {cname} : {len(pool)} images ({len(real)} avec vraies boites)", fill="black")
    for j, r in enumerate(pick):
        ip = root / "images" / r["split"] / r["file"]
        lp = root / "labels" / r["split"] / (Path(r["file"]).stem + ".txt")
        im = Image.open(ip).convert("RGB")
        W, H = im.size
        dr = ImageDraw.Draw(im)
        for line in lp.read_text().splitlines():
            c, x, y, w, h = line.split()
            col = "red" if names[int(c)] == cname else "yellow"
            dr.rectangle([(float(x) - float(w) / 2) * W, (float(y) - float(h) / 2) * H,
                          (float(x) + float(w) / 2) * W, (float(y) + float(h) / 2) * H],
                         outline=col, width=max(2, W // 160))
        im.thumbnail((T, T))
        x0, y0 = (j % COLS) * T, 22 + (j // COLS) * (T + 14)
        sheet.paste(im, (x0, y0))
        d.text((x0 + 2, y0 + T), f"{r['source'][:10]}{' (boite pleine)' if r['full_image_box']=='True' else ''}", fill="black")
    out = root / f"classes_check_{cname}.png"
    sheet.save(out)
    print(out)
