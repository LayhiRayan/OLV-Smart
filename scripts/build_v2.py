"""Construit merged_v2 a partir de merged_v1, SANS toucher aux splits val/test.

Corrections automatiques (split TRAIN uniquement, images a vraies boites prof_arina + tfg) :
  1. AJOUT  : une detection confiante du modele qui ne recouvre aucune etiquette existante
              (lesions non annotees) est ajoutee. Jamais pour olive_fly.
  2. RECLASSEMENT : une etiquette dont le modele, tres confiant, dit qu'elle est d'une autre classe
              (meme boite, IoU>=0.5) est reclassee. Paire anthracnose<->olive_fly exclue (ambigue : expert).
Val/test restent identiques a v1 -> les scores v1 et v2 restent comparables, sans circularite.
Sortie : data\\merged_v2\\ + changes.csv + a_valider_expert.csv + planches review_*.png

Usage : python scripts\\build_v2.py [--weights ...] [--add-conf 0.55] [--fix-conf 0.85]
"""
import os, sys, csv, shutil, random, argparse
os.environ["PIN_MEMORY"] = "False"
from pathlib import Path
import numpy as np, cv2, yaml

NAMES = ["peacock_spot", "aculus", "anthracnose", "black_scale", "psyllid", "tuberculosis", "olive_fly"]
OLIVE, ANTHR = 6, 2

def iou_inter(a, b):
    x1, y1, x2, y2 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return (inter / u if u > 0 else 0.0), inter

def read_gt(path):
    """-> liste (cls, [x1,y1,x2,y2] normalise)"""
    out = []
    if path.exists():
        for ln in path.read_text().splitlines():
            p = ln.split()
            if len(p) >= 5:
                c = int(p[0]); cx, cy, w, h = map(float, p[1:5])
                out.append((c, [cx - w/2, cy - h/2, cx + w/2, cy + h/2]))
    return out

def write_label(path, items):
    lines = []
    for c, b in items:
        b = [min(1.0, max(0.0, v)) for v in b]
        lines.append(f"{c} {(b[0]+b[2])/2:.6f} {(b[1]+b[3])/2:.6f} {b[2]-b[0]:.6f} {b[3]-b[1]:.6f}")
    path.write_text("\n".join(lines) + ("\n" if lines else ""))

def decide(preds, gts, add_conf, fix_conf):
    """preds: [(conf, cls, box_norm)] ; gts: [(cls, box_norm)] -> (ajouts, reclassements)"""
    adds, rel = [], []
    for i, (gc, gb) in enumerate(gts):
        if gc == OLIVE: continue
        best = None
        for conf, pc, pb in preds:
            if conf < fix_conf or pc == gc or pc == OLIVE or {pc, gc} == {ANTHR, OLIVE}: continue
            v, _ = iou_inter(pb, gb)
            if v >= 0.5 and (best is None or conf > best[0]): best = (conf, pc, v)
        if best: rel.append((i, best[1], best[0]))
    for conf, pc, pb in preds:
        if conf < add_conf or pc == OLIVE: continue
        area = (pb[2]-pb[0]) * (pb[3]-pb[1])
        if area < 0.0005 or area > 0.8: continue
        ok = True
        for gc, gb in gts:
            v, inter = iou_inter(pb, gb)
            ga = (gb[2]-gb[0]) * (gb[3]-gb[1])
            if v >= 0.3 or inter / area >= 0.6 or (ga > 0 and inter / ga >= 0.6): ok = False; break
        if ok: adds.append((conf, pc, pb))
    return adds, rel

def link_or_copy(src, dst):
    if dst.exists(): return
    try: os.link(src, dst)
    except OSError: shutil.copy2(src, dst)

def sheet(files, v2, split, red_boxes, out_png):
    """planche 4x3 : vert = etiquette, rouge = boite ajoutee / reclassee."""
    tiles = []
    for f in files:
        im = cv2.imread(str(v2 / "images" / split / f)); h, w = im.shape[:2]
        t = max(2, w // 300)
        for c, b in read_gt(v2 / "labels" / split / (Path(f).stem + ".txt")):
            p1 = (int(b[0]*w), int(b[1]*h)); p2 = (int(b[2]*w), int(b[3]*h))
            red = any(abs(b[0]-r[1][0]) < 1e-3 and abs(b[1]-r[1][1]) < 1e-3 for r in red_boxes.get(f, []))
            col = (0, 0, 255) if red else (0, 200, 0)
            cv2.rectangle(im, p1, p2, col, t)
            cv2.putText(im, NAMES[c], (p1[0], p1[1] + 22), 0, max(0.6, w / 900), col, 2)
        tiles.append(cv2.resize(im, (480, 360)))
    while len(tiles) % 4: tiles.append(np.zeros((360, 480, 3), np.uint8))
    cv2.imwrite(str(out_png), np.vstack([np.hstack(tiles[i:i+4]) for i in range(0, len(tiles), 4)]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=r"D:\projet_olv\runs\yolo11s_v1\weights\best.pt")
    ap.add_argument("--src", default=r"D:\projet_olv\data\merged_v1")
    ap.add_argument("--dst", default=r"D:\projet_olv\data\merged_v2")
    ap.add_argument("--add-conf", type=float, default=0.70)
    ap.add_argument("--fix-conf", type=float, default=0.85)
    a = ap.parse_args()
    from ultralytics import YOLO
    src, dst = Path(a.src), Path(a.dst)
    man = list(csv.DictReader(open(src / "manifest.csv", encoding="utf-8")))
    info = {r["file"]: r for r in man}
    # 1) copie (images en liens physiques : pas d'espace disque en plus)
    for split in ("train", "val", "test"):
        (dst / "images" / split).mkdir(parents=True, exist_ok=True)
        (dst / "labels" / split).mkdir(parents=True, exist_ok=True)
        for p in (src / "images" / split).iterdir():
            link_or_copy(p, dst / "images" / split / p.name)
        for p in (src / "labels" / split).glob("*.txt"):
            shutil.copy2(p, dst / "labels" / split / p.name)
    cfg = yaml.safe_load(open(src / "data.yaml", encoding="utf-8")); cfg["path"] = str(dst)
    yaml.safe_dump(cfg, open(dst / "data.yaml", "w", encoding="utf-8"))
    shutil.copy2(src / "manifest.csv", dst / "manifest.csv")

    model = YOLO(a.weights)
    def predict(files, split, conf, bs=8):
        # par petits paquets : avec une longue liste, la version d'ultralytics traite tout d'un coup (memoire GPU saturee)
        for i in range(0, len(files), bs):
            chunk = files[i:i + bs]
            res = model.predict([str(src / "images" / split / f) for f in chunk], conf=conf,
                                imgsz=640, device=0, verbose=False)
            for f, r in zip(chunk, res):
                yield f, [(float(b.conf), int(b.cls), b.xyxyn[0].tolist()) for b in r.boxes]

    # 2) corrections TRAIN (images a vraies boites prof/tfg)
    tr = [r["file"] for r in man if r["split"] == "train" and r["source"] in ("prof_arina", "tfg")]
    changes, add_by_file, rel_by_file = [], {}, {}
    for f, preds in predict(tr, "train", min(a.add_conf, a.fix_conf)):
        lbl = dst / "labels" / "train" / (Path(f).stem + ".txt")
        gts = read_gt(lbl)
        adds, rel = decide(preds, gts, a.add_conf, a.fix_conf)
        if any(c == OLIVE for c, _ in gts):   # images olive_fly : classe ambigue avec anthracnose, aucun ajout automatique
            adds = []
        if not adds and not rel: continue
        new = [(c, b) for c, b in gts]
        for i, pc, conf in rel:
            changes.append(dict(file=f, split="train", action="reclasse", de=NAMES[gts[i][0]], vers=NAMES[pc], conf=round(conf, 3)))
            new[i] = (pc, gts[i][1]); rel_by_file.setdefault(f, []).append((pc, gts[i][1]))
        for conf, pc, pb in adds:
            changes.append(dict(file=f, split="train", action="ajout", de="", vers=NAMES[pc], conf=round(conf, 3)))
            new.append((pc, pb)); add_by_file.setdefault(f, []).append((pc, pb))
        write_label(lbl, new)
    with open(dst / "changes.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["file", "split", "action", "de", "vers", "conf"]); wr.writeheader(); wr.writerows(changes)

    # 3) liste pour l'expert : desaccords confiants + toutes les images olive_fly (val/test/train, NON modifies)
    expert = []
    for split in ("val", "test"):
        fl = [r["file"] for r in man if r["split"] == split and r["source"] in ("prof_arina", "tfg")]
        for f, preds in predict(fl, split, 0.6):
            for gc, gb in read_gt(src / "labels" / split / (Path(f).stem + ".txt")):
                for conf, pc, pb in preds:
                    v, _ = iou_inter(pb, gb)
                    if v >= 0.5 and pc != gc:
                        expert.append(dict(file=f, split=split, etiquette=NAMES[gc], modele=NAMES[pc], conf=round(conf, 2), iou=round(v, 2), raison="desaccord"))
    for split in ("train", "val", "test"):
        for p in (src / "labels" / split).glob("*.txt"):
            if any(c == OLIVE for c, _ in read_gt(p)):
                f = next((x for x in info if Path(x).stem == p.stem), p.stem)
                expert.append(dict(file=f, split=split, etiquette="olive_fly", modele="", conf="", iou="", raison="olive_fly ambigu avec anthracnose"))
    with open(dst / "a_valider_expert.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["file", "split", "etiquette", "modele", "conf", "iou", "raison"]); wr.writeheader(); wr.writerows(expert)

    # 4) planches de controle (echantillon aleatoire)
    random.seed(0)
    for name, d in (("ajouts", add_by_file), ("reclasses", rel_by_file)):
        fs = random.sample(list(d), min(24, len(d)))
        for i in range(0, len(fs), 12):
            sheet(fs[i:i+12], dst, "train", d, dst / f"review_{name}_{i//12+1}.png")

    n_add = sum(c["action"] == "ajout" for c in changes); n_rel = sum(c["action"] == "reclasse" for c in changes)
    print(f"\nImages train examinees : {len(tr)}")
    print(f"Boites AJOUTEES : {n_add}   RECLASSEES : {n_rel}   images modifiees : {len(set(c['file'] for c in changes))}")
    for n in NAMES:
        print(f"  {n:14s} +{sum(c['action']=='ajout' and c['vers']==n for c in changes):4d}   reclasse vers {sum(c['action']=='reclasse' and c['vers']==n for c in changes):3d}")
    print(f"A valider par un expert : {len(expert)} lignes -> {dst / 'a_valider_expert.csv'}")
    print("Planches de controle :", dst, "(review_ajouts_*.png, review_reclasses_*.png)")

if __name__ == "__main__":
    main()
