"""OLV - Detection des maladies de l'olivier (YOLO11n 'vue lointaine', 960 px) + suivi ByteTrack.
Serveur FastAPI : image -> detections ; video -> comptage des lesions par maladie + captures."""
import os, time, uuid, shutil, threading, subprocess, math
from pathlib import Path
from collections import defaultdict, Counter
import cv2, numpy as np
from fastapi import FastAPI, UploadFile, File, Form, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

os.environ.setdefault("PIN_MEMORY", "False")
from ultralytics import YOLO

BASE = Path(__file__).parent
WEIGHTS = Path(os.environ.get("OLV_WEIGHTS", BASE.parent / "models" / "olv_yolo11n_loin.pt"))
WORK = Path(os.environ.get("OLV_WORK", "/tmp/olv_jobs")); WORK.mkdir(parents=True, exist_ok=True)
IMGSZ = int(os.environ.get("OLV_IMGSZ", "960"))
DEVICE = os.environ.get("OLV_DEVICE", "cuda:0" if __import__("torch").cuda.is_available() else "cpu")
MAX_MB = int(os.environ.get("OLV_MAX_MB", "300"))

NAMES = ["peacock_spot", "aculus", "anthracnose", "black_scale", "psyllid", "tuberculosis", "olive_fly"]
FR = {"peacock_spot": "Œil de paon", "aculus": "Aculus (acarien)", "anthracnose": "Anthracnose", "black_scale": "Cochenille noire",
      "psyllid": "Psylle", "tuberculosis": "Tuberculose (nodosité)", "olive_fly": "Mouche de l’olivier"}
HEX = ["#e4572e", "#f2a900", "#14b8a6", "#76b041", "#7a4e2d", "#b05ce6", "#2f6fed"]
BGR = [tuple(int(h[i:i + 2], 16) for i in (5, 3, 1)) for h in HEX]

app = FastAPI(title="OLV - maladies de l'olivier")
model = YOLO(str(WEIGHTS)); model.to(DEVICE)
LOCK = threading.Lock()              # un seul calcul a la fois sur le modele
JOBS: dict[str, dict] = {}

def cleanup(max_age=3600 * 3):
    now = time.time()
    for d in WORK.iterdir():
        if d.is_dir() and now - d.stat().st_mtime > max_age:
            shutil.rmtree(d, ignore_errors=True); JOBS.pop(d.name, None)

def draw(im, boxes, ids=None, t=None):
    t = t or max(2, im.shape[1] // 500); fs = max(0.5, im.shape[1] / 1500)
    for k, (c, cf, b) in enumerate(boxes):
        col = BGR[c]; p1, p2 = (int(b[0]), int(b[1])), (int(b[2]), int(b[3]))
        cv2.rectangle(im, p1, p2, col, t)
        lab = f"{FR[NAMES[c]]} {cf:.0%}" if ids is None else f"#{ids[k]} {FR[NAMES[c]]} {cf:.0%}"
        (tw, th), _ = cv2.getTextSize(lab, 0, fs, max(1, t - 1))
        y0 = max(th + 6, p1[1]); cv2.rectangle(im, (p1[0], y0 - th - 8), (p1[0] + tw + 8, y0), col, -1)
        cv2.putText(im, lab, (p1[0] + 4, y0 - 5), 0, fs, (255, 255, 255), max(1, t - 1), cv2.LINE_AA)
    return im

def save_jpg(path, im, w=1280):
    h0, w0 = im.shape[:2]
    if w0 > w: im = cv2.resize(im, (w, int(h0 * w / w0)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(path), im, [cv2.IMWRITE_JPEG_QUALITY, 88])

@app.get("/api/health")
def health(): return {"ok": True, "device": DEVICE, "imgsz": IMGSZ, "weights": WEIGHTS.name}

async def store(upload: UploadFile, dst: Path):
    size = 0
    with open(dst, "wb") as f:
        while chunk := await upload.read(1 << 20):
            size += len(chunk)
            if size > MAX_MB * 1e6: f.close(); dst.unlink(missing_ok=True); raise HTTPException(413, f"Fichier trop gros (max {MAX_MB} Mo)")
            f.write(chunk)

# ------------------------------------------------------------------ image
@app.post("/api/image")
async def analyse_image(file: UploadFile = File(...), conf: float = Form(0.35)):
    cleanup(); jid = uuid.uuid4().hex[:10]; d = WORK / jid; d.mkdir()
    src = d / "src"; await store(file, src)
    im = cv2.imdecode(np.fromfile(str(src), np.uint8), cv2.IMREAD_COLOR)
    if im is None: raise HTTPException(400, "Image illisible")
    with LOCK:
        r = model.predict(im, imgsz=IMGSZ, conf=conf, device=DEVICE, verbose=False)[0]
    boxes = [(int(c), float(cf), b) for c, cf, b in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist())]
    out = draw(im.copy(), boxes); save_jpg(d / "annotee.jpg", out)
    cnt = Counter(NAMES[c] for c, _, _ in boxes)
    dets = [dict(classe=NAMES[c], nom=FR[NAMES[c]], conf=round(cf, 3), box=[round(v) for v in b]) for c, cf, b in boxes]
    return {"id": jid, "type": "image", "total": len(boxes), "largeur": im.shape[1], "hauteur": im.shape[0],
            "par_maladie": [dict(classe=k, nom=FR[k], couleur=HEX[NAMES.index(k)], nombre=v) for k, v in cnt.most_common()],
            "detections": dets, "image": f"/api/files/{jid}/annotee.jpg"}

# ------------------------------------------------------------------ video
def run_video(jid: str, conf: float, mode: str):
    job = JOBS[jid]; d = WORK / jid; src = d / "src.mp4"
    try:
        cap = cv2.VideoCapture(str(src)); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); W = int(cap.get(3)); H = int(cap.get(4)); cap.release()
        if total <= 0: raise RuntimeError("Video illisible")
        target = {"rapide": 3.0, "equilibre": 6.0, "precis": 12.0}.get(mode, 6.0)
        stride = max(1, int(round(fps / target))); eff_fps = fps / stride
        min_frames = max(3, int(round(eff_fps * 0.8)))            # une lesion doit etre vue ~0,8 s pour etre comptee
        votes = defaultdict(lambda: np.zeros(len(NAMES))); frames = defaultdict(list); maxc = defaultdict(float)
        best_crop = {}; per_sec = defaultdict(lambda: defaultdict(set)); confirmed = set()
        best_frame = {}                                           # classe -> (score, image annotee)
        series = []; expected = int(math.ceil(total / stride)); job["stage"] = "detect"; t_start = time.time()
        out_dir = d / "cap"; out_dir.mkdir()
        writer = None; ann_path = d / "annotee_raw.mp4"
        with LOCK:
            stream = model.track(source=str(src), tracker="bytetrack.yaml", persist=False, stream=True, conf=conf,
                                 imgsz=IMGSZ, device=DEVICE, verbose=False, vid_stride=stride)
            for i, r in enumerate(stream):
                fi = i * stride; im = r.orig_img; boxes, ids = [], []
                if r.boxes is not None and r.boxes.id is not None:
                    for tid, c, cf, b in zip(r.boxes.id.int().tolist(), r.boxes.cls.int().tolist(), r.boxes.conf.tolist(), r.boxes.xyxy.tolist()):
                        votes[tid][c] += cf; frames[tid].append(fi); maxc[tid] = max(maxc[tid], cf)
                        cur = int(votes[tid].argmax())
                        if len(frames[tid]) >= min_frames: confirmed.add(tid); per_sec[int(fi / fps)][cur].add(tid)
                        boxes.append((cur, cf, b)); ids.append(tid)
                        x1, y1, x2, y2 = [int(v) for v in b]; pad = int(0.15 * max(x2 - x1, y2 - y1)) + 6
                        crop = im[max(0, y1 - pad):y2 + pad, max(0, x1 - pad):x2 + pad]
                        if crop.size and (tid not in best_crop or cf > best_crop[tid][0]): best_crop[tid] = (cf, cur, crop.copy(), fi)
                ann = draw(im.copy(), boxes, ids)
                n_conf = len(confirmed)
                cv2.rectangle(ann, (0, 0), (int(ann.shape[1] * 0.26), int(34 * max(1, ann.shape[1] / 1500)) + 14), (30, 60, 35), -1)
                cv2.putText(ann, f"Lesions suivies : {n_conf}", (10, int(30 * max(1, ann.shape[1] / 1500))), 0, max(0.6, ann.shape[1] / 1500), (255, 255, 255), 2, cv2.LINE_AA)
                for c, cf, b in boxes:
                    score = cf * (1 + 0.02 * len(boxes))
                    if c not in best_frame or score > best_frame[c][0]: best_frame[c] = (score, ann.copy(), fi)
                if writer is None:
                    writer = cv2.VideoWriter(str(ann_path), cv2.VideoWriter_fourcc(*"mp4v"), eff_fps, (ann.shape[1], ann.shape[0]))
                writer.write(ann)
                series.append(len(boxes))
                cls_now = Counter(int(votes[t].argmax()) for t in confirmed)
                k = max(1, int(math.ceil(len(series) / 200)))
                cv2.imwrite(str(d / "live_tmp.jpg"), cv2.resize(ann, (640, int(ann.shape[0] * 640 / ann.shape[1])), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 70])
                os.replace(d / "live_tmp.jpg", d / "live.jpg")
                job["live"] = dict(n=i + 1, expected=expected, now=len(boxes), suivies=len(confirmed), v=i + 1, elapsed=round(time.time() - t_start, 1),
                                   series=series[::k], expected_s=int(math.ceil(expected / k)),
                                   counts=[dict(classe=NAMES[c], nom=FR[NAMES[c]], couleur=HEX[c], nombre=n) for c, n in cls_now.most_common()])
                job["progress"] = min(1.0, (i + 1) / max(1, expected))
        if writer: writer.release()
        # re-encodage H.264 pour lecture dans le navigateur
        has_video = False; job["stage"] = "encode"
        if ann_path.exists() and shutil.which("ffmpeg"):
            r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(ann_path), "-vcodec", "libx264", "-preset", "veryfast",
                                "-crf", "26", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(d / "annotee.mp4")], capture_output=True)
            has_video = r.returncode == 0 and (d / "annotee.mp4").exists()
        tracks = []
        for tid in sorted(confirmed):
            cur = int(votes[tid].argmax()); t0, t1 = frames[tid][0] / fps, frames[tid][-1] / fps
            tracks.append(dict(piste=tid, classe=NAMES[cur], nom=FR[NAMES[cur]], debut=round(t0, 1), fin=round(t1, 1), conf=round(maxc[tid], 2)))
        # captures : meilleur plan par maladie + meilleurs recadrages
        caps = []; job["stage"] = "captures"
        for c, (s, img, fi) in sorted(best_frame.items(), key=lambda kv: -kv[1][0]):
            if not any(t["classe"] == NAMES[c] for t in tracks): continue
            fn = f"cap_{NAMES[c]}.jpg"; save_jpg(d / fn, img, 1280)
            caps.append(dict(classe=NAMES[c], nom=FR[NAMES[c]], couleur=HEX[c], seconde=round(fi / fps, 1), image=f"/api/files/{jid}/{fn}"))
        crops = []
        for tid, (cf, c, crop, fi) in sorted(best_crop.items(), key=lambda kv: -kv[1][0]):
            if tid not in confirmed: continue
            fn = f"crop_{tid}.jpg"; save_jpg(d / fn, crop, 420)
            crops.append(dict(piste=tid, classe=NAMES[int(votes[tid].argmax())], nom=FR[NAMES[int(votes[tid].argmax())]], couleur=HEX[int(votes[tid].argmax())],
                              conf=round(cf, 2), seconde=round(fi / fps, 1), image=f"/api/files/{jid}/{fn}"))
        crops = crops[:36]
        cnt = Counter(t["classe"] for t in tracks)
        secs = int(total / fps) + 1
        timeline = [dict(s=s, **{k: len(per_sec[s].get(j, ())) for j, k in enumerate(NAMES)}) for s in range(secs)]
        job.update(status="done", progress=1.0, result={
            "id": jid, "type": "video", "duree": round(total / fps, 1), "fps": round(fps, 1), "images_analysees": int(math.ceil(total / stride)),
            "total": len(tracks), "par_maladie": [dict(classe=k, nom=FR[k], couleur=HEX[NAMES.index(k)], nombre=v) for k, v in cnt.most_common()],
            "pistes": tracks, "captures": caps, "recadrages": crops, "chronologie": timeline,
            "video": f"/api/files/{jid}/annotee.mp4" if has_video else None, "mode": mode})
    except Exception as e:
        job.update(status="error", error=str(e))

@app.post("/api/video")
async def analyse_video(file: UploadFile = File(...), conf: float = Form(0.35), mode: str = Form("equilibre")):
    cleanup(); jid = uuid.uuid4().hex[:10]; d = WORK / jid; d.mkdir()
    await store(file, d / "src.mp4")
    JOBS[jid] = {"status": "running", "progress": 0.0}
    threading.Thread(target=run_video, args=(jid, conf, mode), daemon=True).start()
    return {"id": jid}

@app.get("/api/jobs/{jid}")
def job(jid: str):
    j = JOBS.get(jid)
    if not j: raise HTTPException(404, "Analyse introuvable (expiree ?)")
    return j

@app.get("/api/files/{jid}/{name}")
def files(jid: str, name: str):
    p = (WORK / jid / name).resolve()
    if WORK.resolve() not in p.parents or not p.is_file(): raise HTTPException(404)
    return FileResponse(p, headers={"Cache-Control": "no-store"} if name.startswith("live") else None)

app.mount("/static", StaticFiles(directory=str(BASE / "static")), name="static")
@app.get("/")
def index(): return FileResponse(BASE / "static" / "index.html")
