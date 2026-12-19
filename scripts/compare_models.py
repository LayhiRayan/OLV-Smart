"""Compare plusieurs detecteurs avec le MEME protocole (donnees, graine, resolution, 100 epoques max,
patience 20, optimiseur AdamW lr0=0.001, best.pt). Seule difference tolere : la taille de lot (VRAM 6 Go).
Choix sur la VALIDATION uniquement ; le split test n'est jamais utilise ici.

Usage : python scripts\\compare_models.py                (tous les modeles)
        python scripts\\compare_models.py yolo11n yolov8s (seulement ceux-la)
Reprise : un modele deja entraine (best.pt present) n'est pas re-entraine.
Version du dataset : variable d'environnement OLV_VER (defaut v1).
Sortie  : reports\\comparaison_val_<version>.csv
"""
import os, sys, csv
os.environ["PIN_MEMORY"] = "False"
from pathlib import Path
import yaml
from ultralytics import YOLO

VER = os.environ.get("OLV_VER", "v1")          # version du dataset : set OLV_VER=v2 (PowerShell : $env:OLV_VER="v2")
PROJ = Path(r"D:\projet_olv"); RUNS = PROJ / "runs"; MERGED = PROJ / "data" / f"merged_{VER}"
OUT = PROJ / "reports"; OUT.mkdir(exist_ok=True)
DATA = str(MERGED / "data.yaml")

# nom : (poids, taille de lot, dossier de run)
sfx = "" if VER == "v1" else f"_{VER}"
MODELS = {
    "yolo11n":  ("yolo11n.pt",  16, f"cmp_yolo11n{sfx}"),
    "yolo11s":  ("yolo11s.pt",   8, f"yolo11s_{VER}"),   # entraine par : python scripts\train.py full <version>
    "yolov8s":  ("yolov8s.pt",   8, f"cmp_yolov8s{sfx}"),
    "yolo11m":  ("yolo11m.pt",   8, f"cmp_yolo11m{sfx}"),
    "yolo12s":  ("yolo12s.pt",   8, f"cmp_yolo12s{sfx}"),
    "rtdetr-l": ("rtdetr-l.pt",  4, f"cmp_rtdetr_l{sfx}"),   # transformer (le plus long)
}
COMMON = dict(data=DATA, epochs=100, patience=20, imgsz=640, seed=42, device=0, workers=0,
              optimizer="AdamW", lr0=0.001, project=str(RUNS))

def real_yaml():
    """data yaml limite aux images a vraies boites (prof + tfg) du split val."""
    rows = [r for r in csv.DictReader(open(MERGED / "manifest.csv", encoding="utf-8"))
            if r["split"] == "val" and r["source"] in ("prof_arina", "tfg")]
    lst = MERGED / "list_val_vraies_boites.txt"
    lst.write_text("\n".join(str(MERGED / "images" / "val" / r["file"]) for r in rows), encoding="utf-8")
    cfg = yaml.safe_load(open(MERGED / "data.yaml", encoding="utf-8"))
    cfg.update({"path": str(MERGED), "val": str(lst), "test": str(lst)})
    p = MERGED / "data_val_vraies_boites.yaml"
    yaml.safe_dump(cfg, open(p, "w", encoding="utf-8")); return str(p)

if __name__ == "__main__":
    wanted = sys.argv[1:] or list(MODELS)
    csv_path = OUT / f"comparaison_val_{VER}.csv"
    done = {}
    if csv_path.exists():
        for r in csv.DictReader(open(csv_path, encoding="utf-8")): done[r["modele"]] = r
    for key in wanted:
        if key not in MODELS: print("modele inconnu :", key); continue
        w, bs, name = MODELS[key]
        run = RUNS / name; best = run / "weights" / "best.pt"; marker = run / "done.txt"
        finished = marker.exists() or key == "yolo11s"          # yolo11s_<version> : entraine avant ce script
        try:
            if not run.exists():
                YOLO(w).train(**COMMON, batch=bs, name=name)
            elif not finished:                                   # run interrompu (veille, coupure...) : on le REPREND
                print("reprise de", name)
                YOLO(str(run / "weights" / "last.pt")).train(resume=True)
            marker.write_text("ok")
        except Exception as e:
            print("ECHEC", key, repr(e)); continue
        m = YOLO(str(best))
        ra = m.val(data=DATA, split="val", imgsz=640, device=0, workers=0, verbose=False, plots=False)
        rr = m.val(data=real_yaml(), split="val", imgsz=640, device=0, workers=0, verbose=False, plots=False)
        res_csv = RUNS / name / "results.csv"
        n_ep = max(0, sum(1 for _ in open(res_csv)) - 1) if res_csv.exists() else ""
        done[key] = dict(modele=key, batch=bs, epoques=n_ep,
                         mAP50_val=round(ra.box.map50, 3), mAP50_95_val=round(ra.box.map, 3),
                         mAP50_vraies_boites=round(rr.box.map50, 3), mAP50_95_vraies_boites=round(rr.box.map, 3),
                         ms_par_image=round(ra.speed["inference"], 1),
                         params_M=round(sum(p.numel() for p in m.model.parameters()) / 1e6, 2),
                         poids_MB=round(best.stat().st_size / 1e6, 1))
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=list(next(iter(done.values())).keys())); wr.writeheader()
            wr.writerows(done.values())
        print(done[key])
    print("\nEcrit :", csv_path)
