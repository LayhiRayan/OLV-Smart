"""Fine-tuning YOLO11n vue lointaine sur merged_aug (a lancer sur la RTX 3060).
Depuis D:/projet_olv :
python _repo/augmentation/finetune_far.py --weights runs/yolo11n_loin/weights/best.pt --data D:/projet_olv/data/merged_aug/data.yaml"""
import argparse


def main():
    from ultralytics import YOLO
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--name', default='ft_far_aug_v3')
    ap.add_argument('--project', default='D:/projet_olv/runs/ft')
    ap.add_argument('--seed', type=int, default=42)
    ap.add_argument('--scale', type=float, default=0.4, help='0.9 = zoom fort, comme le modele vue lointaine')
    ap.add_argument('--degrees', type=float, default=15, help='0 = pas de rotation en ligne')
    a = ap.parse_args()
    m = YOLO(a.weights)
    m.train(data=a.data, imgsz=960, epochs=60, patience=15, batch=8, lr0=2e-4, optimizer='AdamW', cos_lr=True,
            freeze=10, seed=a.seed, project=a.project, name=a.name, workers=4, close_mosaic=10, degrees=a.degrees,
            flipud=0.5, fliplr=0.5, scale=a.scale, hsv_h=0.02, hsv_s=0.6, hsv_v=0.4)
    best = f'{a.project}/{a.name}/weights/best.pt'
    r = YOLO(best).val(data=a.data, split='test', imgsz=960, conf=0.001)
    print('mAP50 test:', r.box.map50, '| par classe:', r.box.ap50)


if __name__ == '__main__':
    main()
