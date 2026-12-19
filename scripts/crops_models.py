"""Compare les familles du catalogue sur des RECADRAGES de lesions (boites annotees de merged_v1) :
   baseline couleur/texture + SVM, ResNet18, EfficientNet-B0, ConvNeXt-Tiny, ViT-Tiny.
Ce sont des classifieurs (pas des detecteurs) : ils servent de comparaison et de 2e etage possible.
Choix du meilleur epoch sur la VALIDATION ; le test n'est evalue que si --test est donne (une seule fois).

Usage : python scripts\\crops_models.py svm
        python scripts\\crops_models.py resnet18 [--opt adamw|sgd] [--epochs 15] [--no-pretrained]
        modes : svm | resnet18 | efficientnet_b0 | convnext_tiny | vit_tiny   (vit_tiny : pip install timm)
Sorties : reports\\crops_<mode>_val.csv, matrice de confusion png, ligne ajoutee a reports\\comparaison_crops.csv
"""
import os, sys, csv, time, argparse
from pathlib import Path
import numpy as np, cv2

VER = os.environ.get("OLV_VER", "v1")
MERGED = Path(rf"D:\projet_olv\data\merged_{VER}"); OUT = Path(r"D:\projet_olv\reports"); OUT.mkdir(exist_ok=True)
NAMES = ["peacock_spot", "aculus", "anthracnose", "black_scale", "psyllid", "tuberculosis", "olive_fly"]
SIZE = 160

def load_crops(split):
    """-> X uint8 (n,SIZE,SIZE,3 RGB), y, real (True = boite annotee a la main : prof/tfg)"""
    X, y, real = [], [], []
    for r in csv.DictReader(open(MERGED / "manifest.csv", encoding="utf-8")):
        if r["split"] != split: continue
        lbl = MERGED / "labels" / split / (Path(r["file"]).stem + ".txt")
        if not lbl.exists() or not lbl.read_text().strip(): continue
        im = cv2.imread(str(MERGED / "images" / split / r["file"]))
        if im is None: continue
        h, w = im.shape[:2]
        for ln in lbl.read_text().splitlines():
            p = ln.split()
            if len(p) < 5: continue
            c = int(p[0]); cx, cy, bw, bh = map(float, p[1:5])
            mx, my = bw * w * 0.10, bh * h * 0.10                       # 10 % de marge
            x1, y1 = max(0, int(cx*w - bw*w/2 - mx)), max(0, int(cy*h - bh*h/2 - my))
            x2, y2 = min(w, int(cx*w + bw*w/2 + mx)), min(h, int(cy*h + bh*h/2 + my))
            if x2 - x1 < 24 or y2 - y1 < 24: continue
            X.append(cv2.cvtColor(cv2.resize(im[y1:y2, x1:x2], (SIZE, SIZE), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
            y.append(c); real.append(r["source"] in ("prof_arina", "tfg"))
    return np.array(X, np.uint8), np.array(y), np.array(real)

def report(tag, y, pred, real, extra=None):
    from sklearn.metrics import f1_score, accuracy_score, classification_report, confusion_matrix
    res = {}
    for name, m in (("tous", np.ones_like(real)), ("vraies_boites", real)):
        res[name] = dict(n=int(m.sum()), acc=accuracy_score(y[m], pred[m]),
                         macroF1=f1_score(y[m], pred[m], average="macro", labels=sorted(set(y[m])), zero_division=0))
        print(f"\n=== {tag} / {name} : {m.sum()} recadrages  acc={res[name]['acc']:.3f}  macro-F1={res[name]['macroF1']:.3f}")
        print(classification_report(y[m], pred[m], labels=sorted(set(y[m])), target_names=[NAMES[i] for i in sorted(set(y[m]))], zero_division=0, digits=3))
    m = real
    cm = confusion_matrix(y[m], pred[m], labels=range(7))
    np.savetxt(OUT / f"crops_{tag}_confusion_vraies_boites.csv", cm, fmt="%d", delimiter=",")
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        cmn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(7, 6)); ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(7)); ax.set_yticks(range(7)); ax.set_xticklabels(NAMES, rotation=60, ha="right"); ax.set_yticklabels(NAMES)
        for i in range(7):
            for j in range(7):
                if cm[i, j]: ax.text(j, i, f"{cmn[i, j]:.2f}", ha="center", va="center", fontsize=7, color="white" if cmn[i, j] > .5 else "black")
        ax.set_xlabel("predit"); ax.set_ylabel("vrai"); ax.set_title(f"{tag} - vraies boites (val)")
        fig.tight_layout(); fig.savefig(OUT / f"crops_{tag}_confusion.png", dpi=130); plt.close(fig)
    except Exception as e: print("png non ecrit :", e)
    row = dict(modele=tag, jeu="val", macroF1_tous=round(res["tous"]["macroF1"], 3), macroF1_vraies_boites=round(res["vraies_boites"]["macroF1"], 3),
               acc_vraies_boites=round(res["vraies_boites"]["acc"], 3), **(extra or {}))
    f = OUT / "comparaison_crops.csv"; rows = []
    if f.exists(): rows = [r for r in csv.DictReader(open(f, encoding="utf-8")) if not (r["modele"] == tag and r["jeu"] == "val")]
    rows.append(row)
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(f, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys); wr.writeheader(); wr.writerows(rows)
    print("\nligne ajoutee a", f)

# ---------------- baseline : descripteurs couleur / texture + SVM ----------------
def features(img):
    im = cv2.resize(img, (96, 96)); hsv = cv2.cvtColor(im, cv2.COLOR_RGB2HSV)
    f = []
    for ch, rng in ((0, 180), (1, 256), (2, 256)):
        h = cv2.calcHist([hsv], [ch], None, [16], [0, rng]).ravel(); f.append(h / max(h.sum(), 1))
    g = cv2.cvtColor(im, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx, gy = cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)
    mag, ang = np.sqrt(gx**2 + gy**2), (np.arctan2(gy, gx) + np.pi)
    hm, _ = np.histogram(mag, bins=16, range=(0, 400)); ho, _ = np.histogram(ang, bins=16, range=(0, 2*np.pi), weights=mag)
    f += [hm / max(hm.sum(), 1), ho / max(ho.sum(), 1), [g.mean() / 255, g.std() / 255, mag.mean() / 400]]
    return np.concatenate([np.asarray(v, np.float32).ravel() for v in f])

def run_svm(a):
    from sklearn.svm import SVC
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    t0 = time.time()
    Xtr, ytr, _ = load_crops("train"); Xva, yva, rva = load_crops("val")
    print(f"{len(Xtr)} recadrages train, {len(Xva)} val")
    Ftr = np.array([features(x) for x in Xtr]); Fva = np.array([features(x) for x in Xva])
    clf = make_pipeline(StandardScaler(), SVC(C=10, kernel="rbf", class_weight="balanced")).fit(Ftr, ytr)
    report("svm", yva, clf.predict(Fva), rva, dict(params_M="", temps_s=round(time.time() - t0)))

# ---------------- classifieurs profonds ----------------
def build_net(mode, pretrained):
    import torch.nn as nn, torchvision.models as tv
    if mode == "resnet18":
        m = tv.resnet18(weights=tv.ResNet18_Weights.DEFAULT if pretrained else None); m.fc = nn.Linear(m.fc.in_features, 7)
    elif mode == "efficientnet_b0":
        m = tv.efficientnet_b0(weights=tv.EfficientNet_B0_Weights.DEFAULT if pretrained else None); m.classifier[1] = nn.Linear(m.classifier[1].in_features, 7)
    elif mode == "convnext_tiny":
        m = tv.convnext_tiny(weights=tv.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None); m.classifier[2] = nn.Linear(m.classifier[2].in_features, 7)
    elif mode == "vit_tiny":
        import timm; m = timm.create_model("vit_tiny_patch16_224", pretrained=pretrained, num_classes=7, img_size=SIZE)
    else: raise SystemExit("mode inconnu")
    return m

def run_net(a):
    import torch, torch.nn as nn
    import torchvision.transforms.v2 as T
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(42); np.random.seed(42)
    t0 = time.time()
    Xtr, ytr, _ = load_crops("train"); Xva, yva, rva = load_crops("val")
    print(f"{len(Xtr)} recadrages train, {len(Xva)} val, appareil : {dev}")
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1); std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    aug = T.Compose([T.RandomHorizontalFlip(), T.RandomVerticalFlip(0.2), T.RandomRotation(20), T.RandomResizedCrop(SIZE, scale=(0.7, 1.0)), T.ColorJitter(0.3, 0.3, 0.3, 0.03)])
    to_t = lambda X: torch.from_numpy(X).permute(0, 3, 1, 2).contiguous()
    Ttr, Tva = to_t(Xtr), to_t(Xva)
    net = build_net(a.mode, not a.no_pretrained).to(dev)
    params = sum(p.numel() for p in net.parameters()) / 1e6
    lr = a.lr or (1e-4 if a.mode == "convnext_tiny" else 3e-4)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-2) if a.opt == "adamw" else torch.optim.SGD(net.parameters(), lr=lr * 30, momentum=0.9, weight_decay=1e-4, nesterov=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)
    cnt = np.bincount(ytr, minlength=7); w = (1.0 / np.maximum(cnt, 1))[ytr]          # echantillonnage equilibre
    sampler = torch.utils.data.WeightedRandomSampler(torch.tensor(w, dtype=torch.double), num_samples=len(ytr), replacement=True)
    amp = dev == "cuda"
    scaler = torch.amp.GradScaler(enabled=amp)
    def predict(T_):
        net.eval(); out = []
        with torch.no_grad(), torch.autocast(dev, enabled=amp):
            for i in range(0, len(T_), 128):
                x = (T_[i:i+128].to(dev).float() / 255 - mean) / std
                out.append(net(x).argmax(1).cpu())
        return torch.cat(out).numpy()
    from sklearn.metrics import f1_score
    best, best_state, bad = -1, None, 0
    for ep in range(a.epochs):
        net.train(); idx = list(sampler); tot = 0
        for i in range(0, len(idx), a.batch):
            b = idx[i:i+a.batch]
            x = torch.stack([aug(Ttr[j]) for j in b]).to(dev).float() / 255; x = (x - mean) / std
            y = torch.tensor(ytr[b], device=dev)
            with torch.autocast(dev, enabled=amp): loss = loss_fn(net(x), y)
            opt.zero_grad(set_to_none=True); scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); tot += loss.item() * len(b)
        sched.step()
        pv = predict(Tva); f1 = f1_score(yva, pv, average="macro", labels=sorted(set(yva)), zero_division=0)
        f1r = f1_score(yva[rva], pv[rva], average="macro", labels=sorted(set(yva[rva])), zero_division=0)
        print(f"epoch {ep+1:2d}/{a.epochs}  loss {tot/len(idx):.3f}  val macro-F1 {f1:.3f}  (vraies boites {f1r:.3f})")
        if f1 > best: best, bad = f1, 0; best_state = {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= a.patience: print("arret anticipe"); break
    net.load_state_dict(best_state)
    tag = a.mode + ("" if a.opt == "adamw" else "_sgd") + ("_scratch" if a.no_pretrained else "")
    torch.save(best_state, Path(r"D:\projet_olv\runs") / f"crops_{tag}.pt")
    report(tag, yva, predict(Tva), rva, dict(params_M=round(params, 2), temps_s=round(time.time() - t0), epoques=ep + 1, optimiseur=a.opt, transfert="non" if a.no_pretrained else "oui"))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["svm", "resnet18", "efficientnet_b0", "convnext_tiny", "vit_tiny"])
    ap.add_argument("--opt", default="adamw", choices=["adamw", "sgd"])
    ap.add_argument("--epochs", type=int, default=15); ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--batch", type=int, default=64); ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--no-pretrained", action="store_true", help="sans transfert learning (comparaison avec/sans, cf. protocole)")
    a = ap.parse_args()
    run_svm(a) if a.mode == "svm" else run_net(a)
