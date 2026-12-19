"""Evalue un modele sur les images a VRAIES boites (prof_arina + tfg), separement des images CNN.
Usage : python scripts\\eval_real.py runs\\yolo11s_v1\\weights\\best.pt [val|test]
"""
import os, sys, csv
os.environ["PIN_MEMORY"] = "False"
from pathlib import Path
import yaml
from ultralytics import YOLO

MERGED = Path(r"D:\projet_olv\data\merged_v1")
OUT = Path(r"D:\projet_olv\reports"); OUT.mkdir(exist_ok=True)
weights = sys.argv[1] if len(sys.argv) > 1 else r"D:\projet_olv\runs\yolo11s_v1\weights\best.pt"
split = sys.argv[2] if len(sys.argv) > 2 else "val"

rows = list(csv.DictReader(open(MERGED / "manifest.csv", encoding="utf-8")))
subsets = {
    "toutes": lambda r: True,
    "vraies_boites (prof+tfg)": lambda r: r["source"] in ("prof_arina", "tfg"),
    "cnn (boites plein cadre + saines)": lambda r: r["source"] == "cnn_turquie",
}
base = yaml.safe_load(open(MERGED / "data.yaml", encoding="utf-8"))
model = YOLO(weights)
table = []
for name, keep in subsets.items():
    files = [MERGED / "images" / split / r["file"] for r in rows if r["split"] == split and keep(r)]
    tag = name.split()[0]
    lst = MERGED / f"list_{split}_{tag}.txt"
    lst.write_text("\n".join(str(f) for f in files), encoding="utf-8")
    cfg = dict(base); cfg.update({"path": str(MERGED), "val": str(lst), "test": str(lst)})
    yml = MERGED / f"data_{split}_{tag}.yaml"
    yaml.safe_dump(cfg, open(yml, "w", encoding="utf-8"))
    r = model.val(data=str(yml), split="val", imgsz=640, device=0, workers=0, verbose=False, plots=False)
    print(f"\n=== {name} : {len(files)} images ({split}) ===  mAP50={r.box.map50:.3f}  mAP50-95={r.box.map:.3f}")
    for i, c in enumerate(r.box.ap_class_index):
        p, rc = r.box.p[i], r.box.r[i]
        f1 = 2 * p * rc / (p + rc) if p + rc else 0
        print(f"  {r.names[c]:14s} P={p:.2f} R={rc:.2f} F1={f1:.2f} mAP50={r.box.ap50[i]:.3f} mAP50-95={r.box.ap[i]:.3f}")
        table.append({"jeu": name, "split": split, "classe": r.names[c], "P": round(p, 3), "R": round(rc, 3),
                      "F1": round(f1, 3), "mAP50": round(r.box.ap50[i], 3), "mAP50-95": round(r.box.ap[i], 3)})
out = OUT / f"eval_real_{split}.csv"
with open(out, "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=table[0].keys()); w.writeheader(); w.writerows(table)
print("\nEcrit :", out)
