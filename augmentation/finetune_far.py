"""Fine-tuning YOLO11n vue lointaine sur merged_v2 (à lancer sur la RTX 3060).
python finetune_far.py --weights D:/projet_olv/<poids_vue_lointaine>.pt --data D:/projet_olv/data/merged_v2/data.yaml"""
import argparse
from ultralytics import YOLO
ap = argparse.ArgumentParser(); ap.add_argument('--weights', required=True); ap.add_argument('--data', required=True)
ap.add_argument('--name', default='ft_far_aug'); a = ap.parse_args()
m = YOLO(a.weights)
m.train(data=a.data, imgsz=960, epochs=60, patience=15, batch=8, lr0=2e-4, optimizer='AdamW', cos_lr=True,
        freeze=10, seed=42, project='runs', name=a.name, workers=4, close_mosaic=10, degrees=15, flipud=0.5, fliplr=0.5,
        scale=0.4, hsv_h=0.02, hsv_s=0.6, hsv_v=0.4)
r = YOLO(f'runs/{a.name}/weights/best.pt').val(data=a.data, split='test', imgsz=960, conf=0.001)
print('mAP50 test:', r.box.map50, '| par classe:', r.box.ap50)
