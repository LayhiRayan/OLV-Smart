# Détection des maladies de l'olivier (YOLO11 + ByteTrack)

Projet EMSI – détection de 7 maladies/ravageurs de l'olivier (4 880 images) avec YOLO11n vue lointaine (960 px) et suivi ByteTrack.

Auteurs : Rayan Layhi, Hatim Koubri, Rafik Ait Ichou.

- `scripts/` : préparation des données, entraînement, évaluation, vidéos
- `notebooks/` : entraînement et pipeline
- `augmentation/` : augmentation des classes rares et fine-tuning
- `evaluation/` : évaluation sur les vraies boîtes, intervalles de confiance (bootstrap), vue lointaine, vidéo
- `results/` : courbes d'entraînement et résumé des résultats
- `app_demo/` : application web de démonstration (FastAPI)

Les données, poids (.pt) et vidéos ne sont pas versionnés.

## Résultats de la phase d'amélioration

Test sur 234 images à vraies boîtes, entrée 960 px. Vue lointaine : mêmes images réduites à 35 %. Vidéo simulée : 68 lésions annotées.

| Modèle | mAP@0.5 gros plans | mAP@0.5 vue lointaine | F1 macro (seuil 0,25) | Pistes vidéo |
|---|---|---|---|---|
| YOLO11n vue lointaine (départ) | 0.477 | **0.466** | 0.457 | **63** |
| Fine-tuné, mode exact, graine 42 | 0.518 | 0.424 | 0.518 | 43 |
| Fine-tuné, mode exact, graine 7 | 0.531 | 0.431 | 0.528 | 43 |

Le modèle fine-tuné est conservé pour les photos, le modèle vue lointaine pour la vidéo. L'essentiel du gain vient de la mouche de l'olive, qui n'a que 23 lésions de test. Aucune vraie vidéo de verger n'a été testée.

## Reproduire

```
python scripts/merge_datasets.py scripts/config_olv.yaml
python augmentation/augmenter_classes_rares.py --src D:/projet_olv/data/merged_v1 --dst D:/projet_olv/data/merged_aug2 --exact
python augmentation/finetune_far.py --weights runs/yolo11n_loin/weights/best.pt --data D:/projet_olv/data/merged_aug2/data.yaml --name ft_far_exact
python evaluation/evaluate.py
python evaluation/evaluate_single_label.py
python evaluation/compare_closeups.py
python evaluation/compare_farview.py
python evaluation/operating_point.py
python evaluation/compare_localisation.py
python evaluation/count_video.py
python evaluation/figures.py
```

`OLV_ROOT` indique le dossier du projet (défaut `D:/projet_olv`). `OLV_DEVICE` choisit la carte graphique (défaut `0`) ou `cpu`.

## Données

- prof_arina : https://universe.roboflow.com/arina-fay/olive-tree-diseases (CC BY 4.0)
- tfg : https://universe.roboflow.com/tfg-pdyjq/olive-tree-diseases-vpe0i (CC BY 4.0)
- cnn_turquie : https://github.com/sinanuguz/CNN_olive_dataset
