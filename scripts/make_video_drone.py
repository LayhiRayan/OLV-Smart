"""Video de survol a partir de VRAIES photos de drone (OliveTreeCrownsDb, Meknes, 5472x3648, 74.7 m).
La camera virtuelle se deplace sur chaque photo (balayage ligne par ligne), puis passe a la photo suivante.
Usage : python scripts\\make_video_drone.py [dossier_images] [nb_images] [taille_fenetre_px]
  defaut : D:\\projet_olv\\data\\raw\\drone_meknes   6   1920
Sortie : videos\\drone_meknes.mp4   (1280x720, 30 i/s)
Remarque : a 1.78 cm/pixel les lesions de feuilles ne sont PAS visibles -> sert a tester les fausses alarmes et la vue lointaine.
"""
import sys
from pathlib import Path
import cv2

src = Path(sys.argv[1] if len(sys.argv) > 1 else r"D:\projet_olv\data\raw\drone_meknes")
n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
Wc = int(sys.argv[3]) if len(sys.argv) > 3 else 1920
Hc = Wc * 9 // 16
OUT = Path(r"D:\projet_olv\videos"); OUT.mkdir(exist_ok=True)
files = sorted([p for p in src.rglob("*") if p.suffix.lower() in (".jpg", ".jpeg")])[:n]
if not files:
    sys.exit(f"Aucune image JPG trouvee dans {src}")
vw = cv2.VideoWriter(str(OUT / "drone_meknes.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
frames = 0
for f in files:
    im = cv2.imread(str(f))
    if im is None: continue
    H, W = im.shape[:2]
    if W < Wc or H < Hc: Wc2 = min(Wc, W); Hc2 = Wc2 * 9 // 16
    else: Wc2, Hc2 = Wc, Hc
    STEP = 10
    rows = [H // 3 - Hc2 // 2, 2 * H // 3 - Hc2 // 2]          # deux passages par photo
    for i, y in enumerate(rows):
        y = max(0, min(H - Hc2, y))
        xs = list(range(0, W - Wc2 + 1, STEP)); xs = xs if i % 2 == 0 else xs[::-1]
        for x in xs:
            vw.write(cv2.resize(im[y:y + Hc2, x:x + Wc2], (1280, 720), interpolation=cv2.INTER_AREA)); frames += 1
    print(f.name, "ok")
vw.release()
print(frames, "images,", round(frames / 30), "s ->", OUT / "drone_meknes.mp4")
