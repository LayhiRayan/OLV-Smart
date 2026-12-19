"""Detection + SUIVI (ByteTrack) des maladies sur une video (simulation du drone), avec comptage par maladie.
Usage : python scripts\\video_track.py videos\\oliveraie.mp4 [--weights ...] [--conf 0.35] [--stride 1] [--min-frames 5]
Sorties (D:\\projet_olv\\reports) :
  video_<nom>_annote.mp4       video avec boites, identifiants de suivi et compteur par maladie
  video_<nom>_pistes.csv       une ligne par objet suivi (classe retenue par vote, duree, confiance)
  video_<nom>_par_seconde.csv  maladies presentes a chaque seconde (pour reperer les zones atteintes)
Une 'piste' = une lesion suivie d'une image a l'autre (identifiant stable) : elle n'est comptee qu'une fois.
La classe d'une piste = vote pondere par la confiance sur toutes ses images. Pistes < --min-frames ignorees (bruit).
"""
import os, sys, csv, argparse
os.environ["PIN_MEMORY"] = "False"
from pathlib import Path
from collections import defaultdict, Counter
import cv2, numpy as np

NAMES = ["peacock_spot", "aculus", "anthracnose", "black_scale", "psyllid", "tuberculosis", "olive_fly"]
COLORS = [(255, 80, 0), (255, 200, 0), (200, 200, 200), (140, 220, 0), (120, 40, 20), (200, 80, 255), (0, 60, 255)]  # BGR
OUT = Path(r"D:\projet_olv\reports")

def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--weights", default=r"D:\projet_olv\runs\yolo11s_v1\weights\best.pt")
    ap.add_argument("--conf", type=float, default=0.35)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--stride", type=int, default=1, help="traiter 1 image sur N (plus rapide)")
    ap.add_argument("--min-frames", type=int, default=5)
    ap.add_argument("--tracker", default="bytetrack.yaml")
    a = ap.parse_args(argv)
    from ultralytics import YOLO
    OUT.mkdir(exist_ok=True)
    stem = Path(a.video).stem
    cap = cv2.VideoCapture(a.video)
    if not cap.isOpened(): raise SystemExit(f"video illisible : {a.video}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0; total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    model = YOLO(a.weights)
    votes = defaultdict(lambda: np.zeros(len(NAMES))); frames = defaultdict(list); maxconf = defaultdict(float)
    per_sec = defaultdict(lambda: defaultdict(set)); confirmed = set()
    writer = None; out_video = OUT / f"video_{stem}_annote.mp4"
    stream = model.track(source=a.video, tracker=a.tracker, persist=True, stream=True, conf=a.conf,
                         imgsz=a.imgsz, device=0, verbose=False, vid_stride=a.stride)
    for i, r in enumerate(stream):
        fi = i * a.stride
        im = r.orig_img.copy(); t = max(2, im.shape[1] // 400); fs = max(0.5, im.shape[1] / 1600)
        if r.boxes is not None and r.boxes.id is not None:
            for tid, c, cf, b in zip(r.boxes.id.int().tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
                votes[tid][c] += cf; frames[tid].append(fi); maxconf[tid] = max(maxconf[tid], cf)
                cur = int(votes[tid].argmax()); ok = len(frames[tid]) >= a.min_frames
                if ok: confirmed.add(tid); per_sec[int(fi / fps)][cur].add(tid)
                col = COLORS[cur] if ok else (150, 150, 150)
                p1, p2 = (int(b[0]), int(b[1])), (int(b[2]), int(b[3]))
                cv2.rectangle(im, p1, p2, col, t)
                cv2.putText(im, f"#{tid} {NAMES[cur]} {cf:.2f}", (p1[0], max(15, p1[1] - 6)), 0, fs, col, max(1, t - 1))
        counts = Counter(int(votes[k].argmax()) for k in confirmed)       # compteur en direct (pistes confirmees)
        cv2.rectangle(im, (0, 0), (int(330 * fs * 1.6), int((len(NAMES) + 1) * 26 * fs * 1.6) + 10), (0, 0, 0), -1)
        cv2.putText(im, f"Lesions suivies : {len(confirmed)}", (8, int(24 * fs * 1.6)), 0, fs * 0.9, (255, 255, 255), 2)
        for k, n in enumerate(NAMES):
            cv2.putText(im, f"{n}: {counts.get(k, 0)}", (8, int((k + 2) * 26 * fs * 1.6)), 0, fs * 0.8, COLORS[k], 2)
        if writer is None:
            writer = cv2.VideoWriter(str(out_video), cv2.VideoWriter_fourcc(*"mp4v"), fps / a.stride, (im.shape[1], im.shape[0]))
        writer.write(im)
        if i % 50 == 0: print(f"image {fi}/{total}  pistes confirmees : {len(confirmed)}", flush=True)
    if writer: writer.release()

    rows = []
    for tid in sorted(confirmed):
        cur = int(votes[tid].argmax())
        rows.append(dict(piste=tid, classe=NAMES[cur], images=len(frames[tid]), debut_s=round(frames[tid][0] / fps, 1),
                         fin_s=round(frames[tid][-1] / fps, 1), conf_max=round(maxconf[tid], 2),
                         part_du_vote=round(votes[tid][cur] / votes[tid].sum(), 2)))
    with open(OUT / f"video_{stem}_pistes.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=["piste", "classe", "images", "debut_s", "fin_s", "conf_max", "part_du_vote"]); wr.writeheader(); wr.writerows(rows)
    with open(OUT / f"video_{stem}_par_seconde.csv", "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh); wr.writerow(["seconde"] + NAMES)
        for s in range(int(total / fps) + 1): wr.writerow([s] + [len(per_sec[s].get(k, ())) for k in range(len(NAMES))])
    print(f"\n=== {stem} : {total} images, {total / fps:.0f} s ===")
    print(f"Lesions suivies (pistes >= {a.min_frames} images) : {len(rows)}")
    for k, n in enumerate(NAMES): print(f"  {n:14s} {sum(r['classe'] == n for r in rows):4d}")
    print("Ecrit :", out_video, "\n       ", OUT / f"video_{stem}_pistes.csv", "\n       ", OUT / f"video_{stem}_par_seconde.csv")

if __name__ == "__main__":
    main()
