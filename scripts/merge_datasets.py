#!/usr/bin/env python3
"""
Fusion de datasets d'images d'olivier de sources differentes vers un seul
dataset YOLO (detection), avec :
  1. remappage des classes vers une taxonomie unique
  2. conversion des datasets de classification (dossiers) en boites
  3. deduplication inter-sources (SHA-256 exact + pHash perceptuel)
  4. split train/val/test PAR GROUPE de doublons (aucune fuite)
  5. manifest.csv complet (source, classe d'origine, groupe, split)

Usage :  python merge_datasets.py config.yaml
Dependances : pip install pillow numpy pyyaml scikit-learn
"""
import csv, hashlib, re, shutil, sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml
from PIL import Image, ImageOps
from sklearn.model_selection import StratifiedGroupKFold

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ----------------------------------------------------------------- utilitaires
def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _dct_matrix(n=32):
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n))
    m[0] *= 1 / np.sqrt(2)
    return m * np.sqrt(2 / n)


_DCT = _dct_matrix(32)


def phash(p: Path) -> int:
    """pHash 64 bits (DCT 32x32, bloc 8x8 basses frequences)."""
    try:
        im = ImageOps.exif_transpose(Image.open(p)).convert("L").resize((32, 32), Image.LANCZOS)
    except Exception:
        return 0
    a = np.asarray(im, dtype=np.float64)
    d = _DCT @ a @ _DCT.T
    blk = d[:8, :8].flatten()
    med = np.median(blk[1:])
    bits = blk > med
    return int("".join("1" if b else "0" for b in bits), 2)


def popcount64(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.uint64)
    c = np.zeros(x.shape, dtype=np.uint8)
    for s in range(0, 64, 8):
        c += POP8[((x >> np.uint64(s)) & np.uint64(0xFF)).astype(np.uint8)]
    return c


POP8 = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


class UF:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


# --------------------------------------------------------------- lecture sources
def read_yolo_source(src, final_idx):
    """Source deja au format YOLO (data.yaml + train/valid/test/images|labels)."""
    root = Path(src["path"])
    names = yaml.safe_load(open(root / "data.yaml", encoding="utf-8"))["names"]
    if isinstance(names, dict):
        names = [names[k] for k in sorted(names)]
    cmap = src["class_map"]
    items, unmapped = [], Counter()
    for split in ("train", "valid", "val", "test"):
        idir = root / split / "images"
        if not idir.exists():
            continue
        for img in sorted(idir.iterdir()):
            if img.suffix.lower() not in IMG_EXT:
                continue
            lab = root / split / "labels" / (img.stem + ".txt")
            boxes, orig = [], set()
            if lab.exists():
                for line in lab.read_text().splitlines():
                    parts = line.split()
                    if len(parts) < 5:
                        continue
                    oname = names[int(parts[0])]
                    orig.add(oname)
                    tgt = cmap.get(oname)
                    if tgt is None:
                        unmapped[oname] += 1
                        continue
                    # segmentation (polygone) -> boite englobante
                    if len(parts) > 5:
                        xs = list(map(float, parts[1::2])); ys = list(map(float, parts[2::2]))
                        x0, x1, y0, y1 = min(xs), max(xs), min(ys), max(ys)
                        parts = [parts[0], (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0]
                    boxes.append((final_idx[tgt], *map(float, parts[1:5])))
            # correction de labels par nom de fichier (ex. images "mouche" etiquetees a tort)
            for rule in src.get("file_class_rules", []):
                if boxes and re.search(rule["pattern"], img.name, re.I):
                    boxes = [(final_idx[rule["cls"]], *b[1:]) for b in boxes]
                    orig = {f"{o}->{rule['cls']}" for o in orig}
                    break
            if not boxes and not src.get("keep_background", False):
                continue
            it = dict(src=src["name"], path=img, boxes=boxes,
                      orig_label="|".join(sorted(orig)) or "background")
            if src.get("rf_groups", False):
                # copies augmentees Roboflow : meme nom avant ".rf." = meme image source
                it["rf_key"] = f"{src['name']}:{img.name.split('.rf.')[0]}"
                it["collapse"] = src.get("collapse_rf", False)
            items.append(it)
    return items, unmapped


def read_folder_source(src, final_idx):
    """Source de classification : un dossier par classe. -> boite pleine image."""
    root = Path(src["path"])
    cmap = src["class_map"]
    items, unmapped = [], Counter()
    for img in sorted(root.rglob("*")):
        if img.suffix.lower() not in IMG_EXT:
            continue
        # la classe = nom du dossier parent le plus proche present dans class_map
        oname = next((q for q in [img.parent.name, img.parent.parent.name] if q in cmap), None)
        if oname is None:
            unmapped[img.parent.name] += 1
            continue
        tgt = cmap[oname]
        if tgt is None:
            unmapped[oname] += 1
            continue
        if tgt == "__background__":   # image saine : fichier d'etiquettes vide (negatif)
            items.append(dict(src=src["name"], path=img, boxes=[], orig_label=oname))
            continue
        box = (final_idx[tgt], 0.5, 0.5, 1.0, 1.0)  # boite pleine image (grossier)
        items.append(dict(src=src["name"], path=img, boxes=[box], orig_label=oname,
                          full_image_box=True))
    return items, unmapped


# ------------------------------------------------------------------------ main
def main(cfg_path):
    cfg = yaml.safe_load(open(cfg_path, encoding="utf-8"))
    classes = cfg["classes"]
    final_idx = {c: i for i, c in enumerate(classes)}
    out = Path(cfg["output"])
    ham = cfg.get("phash_threshold", 6)
    ratios = cfg.get("split", {"train": 0.7, "val": 0.15, "test": 0.15})
    seed = cfg.get("seed", 42)

    # 1. lecture + remappage
    items = []
    for src in cfg["sources"]:
        reader = read_yolo_source if src["type"] == "yolo" else read_folder_source
        got, unm = reader(src, final_idx)
        print(f"[{src['name']}] {len(got)} images retenues ; classes ignorees : {dict(unm) or 'aucune'}")
        items += got
    if not items:
        sys.exit("Aucune image retenue : verifier chemins et class_map.")

    # 2. empreintes
    print("Calcul des empreintes ...")
    for it in items:
        it["sha"] = sha256(it["path"])
        it["ph"] = phash(it["path"])

    # 3. groupes de doublons (exact + perceptuel), toutes sources confondues
    n = len(items)
    uf = UF(n)
    by_sha = defaultdict(list)
    for i, it in enumerate(items):
        by_sha[it["sha"]].append(i)
    for idxs in by_sha.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)
    by_rf = defaultdict(list)           # copies augmentees d'une meme image source
    for i, it in enumerate(items):
        if it.get("rf_key"):
            by_rf[it["rf_key"]].append(i)
    for idxs in by_rf.values():
        for j in idxs[1:]:
            uf.union(idxs[0], j)
    ph = np.array([it["ph"] for it in items], dtype=np.uint64)
    for i in range(n - 1):
        d = popcount64(ph[i + 1:] ^ ph[i])
        for j in np.nonzero(d <= ham)[0]:
            uf.union(i, i + 1 + int(j))
    groups = defaultdict(list)
    for i in range(n):
        groups[uf.find(i)].append(i)
    gid = {}
    for g, (root, idxs) in enumerate(groups.items()):
        for i in idxs:
            gid[i] = g

    # 4. un representant par doublon EXACT (on garde tout le reste du groupe,
    #    mais le groupe reste dans un seul split)
    keep = []
    seen = set()
    prio = {s["name"]: k for k, s in enumerate(cfg["sources"])}  # ordre = priorite
    seen_rf = set()
    n_aug = 0
    for i in sorted(range(n), key=lambda i: prio[items[i]["src"]]):
        if items[i]["sha"] in seen:
            items[i]["dropped"] = "doublon_exact"
            continue
        rk = items[i].get("rf_key")
        if rk and items[i].get("collapse"):     # une seule copie par image source
            if rk in seen_rf:
                items[i]["dropped"] = "copie_augmentee"
                n_aug += 1
                continue
            seen_rf.add(rk)
        seen.add(items[i]["sha"])
        keep.append(i)
    print(f"copies augmentees ecartees (collapse_rf) : {n_aug}")
    # conflits : memes images (groupe) dont les CLASSES FINALES different selon la source
    def final_cls(i):
        return frozenset(classes[b[0]] for b in items[i]["boxes"]) or frozenset(["fond"])
    conflict_rows = []
    for g, idxs in groups.items():
        live = [i for i in idxs if "dropped" not in items[i]]
        srcs = {items[i]["src"] for i in live}
        if len(srcs) > 1 and len({final_cls(i) for i in live}) > 1:
            for i in live:
                conflict_rows.append(dict(group=g, source=items[i]["src"],
                                          classes="|".join(sorted(final_cls(i))),
                                          path=str(items[i]["path"])))
    n_conf = len({r["group"] for r in conflict_rows})
    sizes = sorted((len(v) for v in groups.values()), reverse=True)
    print(f"{n} images lues -> {len(keep)} apres doublons exacts ; "
          f"{len(groups)} groupes ; {n_conf} groupes inter-sources a classes finales differentes (voir conflicts.csv)")
    print(f"plus gros groupes : {sizes[:8]} ; groupes de plus de 5 images : {sum(s > 5 for s in sizes)}")

    # 5. split par groupe, stratifie sur la classe dominante de l'image
    y = np.array([Counter(b[0] for b in items[i]["boxes"]).most_common(1)[0][0]
                  if items[i]["boxes"] else -1 for i in keep])
    grp = np.array([gid[i] for i in keep])
    k = round(1 / ratios["test"])
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    rest_idx, test_idx = next(sgkf.split(np.zeros(len(keep)), y, grp))
    k2 = max(2, round((1 - ratios["test"]) / ratios["val"]))
    sgkf2 = StratifiedGroupKFold(n_splits=k2, shuffle=True, random_state=seed)
    tr, va = next(sgkf2.split(np.zeros(len(rest_idx)), y[rest_idx], grp[rest_idx]))
    split_of = {}
    for j in rest_idx[tr]: split_of[keep[j]] = "train"
    for j in rest_idx[va]: split_of[keep[j]] = "val"
    for j in test_idx: split_of[keep[j]] = "test"

    # 6. ecriture
    if out.exists():
        shutil.rmtree(out)
    for s in ("train", "val", "test"):
        (out / "images" / s).mkdir(parents=True)
        (out / "labels" / s).mkdir(parents=True)
    rows = []
    for i in keep:
        it, s = items[i], split_of[i]
        name = f"{it['src']}_{it['sha'][:12]}{it['path'].suffix.lower()}"
        shutil.copy2(it["path"], out / "images" / s / name)
        with open(out / "labels" / s / (Path(name).stem + ".txt"), "w") as f:
            for c, x, yv, w, h in it["boxes"]:
                f.write(f"{c} {x:.6f} {yv:.6f} {w:.6f} {h:.6f}\n")
        rows.append(dict(file=name, split=s, source=it["src"], orig_label=it["orig_label"],
                         classes="|".join(sorted({classes[b[0]] for b in it["boxes"]})),
                         group=gid[i], full_image_box=it.get("full_image_box", False),
                         sha256=it["sha"], orig_path=str(it["path"])))
    with open(out / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    yaml.safe_dump({"path": str(out.resolve()), "train": "images/train", "val": "images/val",
                    "test": "images/test", "names": {i: c for i, c in enumerate(classes)}},
                   open(out / "data.yaml", "w"), allow_unicode=True)

    if conflict_rows:
        with open(out / "conflicts.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(conflict_rows[0]))
            w.writeheader(); w.writerows(conflict_rows)

    # 7. bilan
    print("\nImages par source et par split (negatifs = images sans boite) :")
    ps = defaultdict(Counter)
    for i in keep:
        ps[items[i]["src"]][split_of[i]] += 1
    for s_, c_ in ps.items():
        print(f"  {s_:14s} " + "  ".join(f"{s}={c_[s]:5d}" for s in ("train", "val", "test")))
    print("  negatifs       " + "  ".join(
        f"{s}={sum(1 for i in keep if split_of[i] == s and not items[i]['boxes']):5d}"
        for s in ("train", "val", "test")))
    print("\nBilan boites par classe et par split :")
    cnt = defaultdict(Counter)
    for i in keep:
        for b in items[i]["boxes"]:
            cnt[classes[b[0]]][split_of[i]] += 1
    for c in classes:
        print(f"  {c:15s} " + "  ".join(f"{s}={cnt[c][s]:5d}" for s in ("train", "val", "test")))
    print("\nSortie :", out.resolve())


if __name__ == "__main__":
    main(sys.argv[1])
