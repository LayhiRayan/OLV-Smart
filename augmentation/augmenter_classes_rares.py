"""Augmentation des classes rares (TRAIN uniquement). Dépendances: opencv-python, numpy, pyyaml.
Usage Windows :  python augmenter_classes_rares.py --src D:/projet_olv/data/merged_v1 --dst D:/projet_olv/data/merged_v2
Val/test sont copiés tels quels (jamais augmentés). Les noms *_aug* sont créés seulement pour le train."""
import argparse, random, shutil, math
from pathlib import Path
import cv2, numpy as np, yaml
NP = np.random.default_rng(42)
EXACT = False
RARES = {3: 2, 4: 6, 5: 4, 6: 8}   # classe -> nb de copies par image (black_scale, psyllid, tuberculosis, olive_fly)

def read_lab(p):
    out = []
    if p.exists():
        for l in p.read_text().splitlines():
            q = l.split()
            if len(q) == 5: out.append([int(q[0])] + [float(v) for v in q[1:]])
    return out

def to_xyxy(l, w, h):
    c, x, y, bw, bh = l
    return c, (x-bw/2)*w, (y-bh/2)*h, (x+bw/2)*w, (y+bh/2)*h

def from_xyxy(c, x1, y1, x2, y2, w, h):
    x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
    if x2-x1 < 4 or y2-y1 < 4: return None
    return [c, (x1+x2)/2/w, (y1+y2)/2/h, (x2-x1)/w, (y2-y1)/h]

def augment(img, labs, rng):
    h, w = img.shape[:2]
    boxes = [to_xyxy(l, w, h) for l in labs]
    # 1) flips
    if rng.random() < .5:
        img = img[:, ::-1]; boxes = [(c, w-x2, y1, w-x1, y2) for c, x1, y1, x2, y2 in boxes]
    if rng.random() < .5:
        img = img[::-1]; boxes = [(c, x1, h-y2, x2, h-y1) for c, x1, y1, x2, y2 in boxes]
    # 2) rotation: mode exact = multiples de 90 deg (boites exactes) ; sinon angle libre
    if EXACT:
        k = rng.choice([0, 1, 2, 3])
        nb = []
        for _ in range(k):
            img = np.ascontiguousarray(np.rot90(img))  # 90 deg anti-horaire
            h, w = img.shape[:2]  # nouvelles dimensions
            boxes = [(c, y1, h - x2, y2, h - x1) for c, x1, y1, x2, y2 in boxes]  # (x,y)->(y, W_old-x), W_old = h_new
        nb = [from_xyxy(c, x1, y1, x2, y2, img.shape[1], img.shape[0]) for c, x1, y1, x2, y2 in boxes]
    else:
        ang = rng.uniform(-30, 30); sc = rng.uniform(0.85, 1.25)
        M = cv2.getRotationMatrix2D((w/2, h/2), ang, sc)
        img = cv2.warpAffine(np.ascontiguousarray(img), M, (w, h), borderMode=cv2.BORDER_REFLECT)
        nb = []
        for c, x1, y1, x2, y2 in boxes:
            pts = np.array([[x1,y1,1],[x2,y1,1],[x2,y2,1],[x1,y2,1]]).T
            r = M @ pts
            bx1, by1, bx2, by2 = r[0].min(), r[1].min(), r[0].max(), r[1].max()
            k = abs(math.cos(math.radians(ang))) + abs(math.sin(math.radians(ang)))
            cx, cy = (bx1+bx2)/2, (by1+by2)/2; bw, bh = (bx2-bx1)/k*1.08, (by2-by1)/k*1.08
            nb.append(from_xyxy(c, cx-bw/2, cy-bh/2, cx+bw/2, cy+bh/2, w, h))
    # 3) photométrie
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 180
    hsv[..., 1] *= rng.uniform(.75, 1.3); hsv[..., 2] *= rng.uniform(.7, 1.3)
    img = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < .3: img = cv2.GaussianBlur(img, (3, 3), 0)
    if rng.random() < .3:
        img = np.clip(img.astype(np.int16) + NP.normal(0, 6, img.shape).astype(np.int16), 0, 255).astype(np.uint8)
    return img, [b for b in nb if b]

def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--src', required=True); ap.add_argument('--dst', required=True)
    ap.add_argument('--seed', type=int, default=42); ap.add_argument('--exact', action='store_true', help='rotations 90 deg seulement'); a = ap.parse_args()
    global EXACT; EXACT = a.exact
    src, dst = Path(a.src), Path(a.dst); rng = random.Random(a.seed)
    for sp in ('train', 'val', 'test'):
        (dst/'images'/sp).mkdir(parents=True, exist_ok=True); (dst/'labels'/sp).mkdir(parents=True, exist_ok=True)
        for f in (src/'images'/sp).glob('*'): shutil.copy2(f, dst/'images'/sp/f.name)
        for f in (src/'labels'/sp).glob('*.txt'): shutil.copy2(f, dst/'labels'/sp/f.name)
    n = {c: 0 for c in RARES}; made = 0
    for f in sorted((src/'images'/'train').glob('*')):
        labs = read_lab(src/'labels'/'train'/(f.stem+'.txt'))
        cl = [l[0] for l in labs if l[0] in RARES]
        if not cl: continue
        k = max(RARES[c] for c in set(cl)); img = cv2.imread(str(f))
        if img is None: continue
        for i in range(k):
            im2, bx = augment(img.copy(), labs, rng)
            if not any(b[0] in RARES for b in bx): continue
            nm = f'{f.stem}_aug{i}'
            cv2.imwrite(str(dst/'images'/'train'/(nm+'.jpg')), im2, [cv2.IMWRITE_JPEG_QUALITY, 95])
            (dst/'labels'/'train'/(nm+'.txt')).write_text('\n'.join(f'{int(b[0])} '+' '.join(f'{v:.6f}' for v in b[1:]) for b in bx))
            made += 1
            for b in bx:
                if b[0] in n: n[b[0]] += 1
    y = yaml.safe_load((src/'data.yaml').read_text()); y['path'] = str(dst.resolve()); y['train'] = 'images/train'; y['val'] = 'images/val'; y['test'] = 'images/test'
    (dst/'data.yaml').write_text(yaml.dump(y, allow_unicode=True))
    print('images créées:', made, '| boîtes ajoutées par classe:', n)
if __name__ == '__main__':
    main()
