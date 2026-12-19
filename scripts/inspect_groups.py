#!/usr/bin/env python3
"""Verification visuelle des plus gros groupes de quasi-doublons.
Usage : python inspect_groups.py D:/projet_olv/data/merged_v1 [nb_groupes=4]
Produit groups_check_1.png, groups_check_2.png, ... dans le dossier du dataset fusionne.
Si les images d'un meme groupe sont clairement DIFFERENTES, le seuil pHash est trop large
(baisser phash_threshold a 4 dans la config)."""
import csv, sys, collections
from pathlib import Path
from PIL import Image, ImageDraw

root = Path(sys.argv[1])
top = int(sys.argv[2]) if len(sys.argv) > 2 else 4
rows = list(csv.DictReader(open(root / "manifest.csv", encoding="utf-8")))
by_g = collections.defaultdict(list)
for r in rows:
    by_g[r["group"]].append(r)
biggest = sorted(by_g.items(), key=lambda kv: -len(kv[1]))[:top]

T, COLS, MAXN = 150, 8, 32
for k, (g, items) in enumerate(biggest, 1):
    items = items[:MAXN]
    nrow = (len(items) + COLS - 1) // COLS
    sheet = Image.new("RGB", (COLS * T, nrow * (T + 16) + 22), "white")
    d = ImageDraw.Draw(sheet)
    d.text((4, 4), f"groupe {g} : {len(by_g[g])} images (32 max affichees)", fill="black")
    for j, r in enumerate(items):
        p = root / "images" / r["split"] / r["file"]
        try:
            im = Image.open(p).convert("RGB"); im.thumbnail((T, T))
        except Exception:
            continue
        x, y = (j % COLS) * T, 22 + (j // COLS) * (T + 16)
        sheet.paste(im, (x, y))
        d.text((x + 2, y + T), f"{r['source'][:9]} {r['classes'][:12]}", fill="black")
    out = root / f"groups_check_{k}.png"
    sheet.save(out)
    print(out, "-", len(by_g[g]), "images, sources :",
          dict(collections.Counter(r["source"] for r in by_g[g])))
