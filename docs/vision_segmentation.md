# Segmentation initiale (Sprint 4)

Responsable : Anas Habachi.

## Objectif

Localiser la région de pneumothorax sur une radiographie : le modèle produit,
pour chaque pixel, la probabilité qu'il appartienne à la zone annotée. Le
masque binaire (seuil `mask_threshold`) permet ensuite de calculer une
**surface relative 2D**, qui sera comparée à la régression directe (besoin B05).

> La surface est une proportion de pixels d'une image 2D. Ce n'est ni un
> volume d'air, ni une gravité clinique, ni une indication thérapeutique.

## Données

- Même dataset (SIIM-ACR, `train-rle.csv`) et **mêmes partitions** que la
  classification (`artifacts/vision/splits/`, graine 42, 70/15/15 stratifié).
- Chargement par `PulmoDataset(split, "segmentation")` : image normalisée
  `[1, 256, 256]` et masque fusionné `[1, 256, 256]`.
- Augmentation d'entraînement : gain/décalage d'intensité uniquement. Aucune
  transformation géométrique, donc image et masque restent alignés.
- Le split `test` n'est jamais chargé pendant l'entraînement ni l'export.

## Modèle (`src/vision/models/unet.py`)

U-Net avec encodeur ResNet18 (`torchvision`) :

| Étape | Taille (entrée 256) | Rôle |
|---|---|---|
| stem, layer1–4 | 128 → 8 px | encodeur : extrait les caractéristiques |
| decoder4 → decoder0 | 16 → 256 px | décodeur : reconstruit le masque |
| skip connections | — | conservent les contours fins |
| head 1×1 | 256 px | un logit par pixel |

- Poids initiaux : **ImageNet**. Le modèle est indépendant du checkpoint de
  classification, afin que l'agent de vérification compare des sorties
  réellement indépendantes.
- Première convolution adaptée au niveau de gris en moyennant les noyaux RGB
  (même stratégie que `classifier.py`).

## Perte et métriques (`src/vision/training/segmentation.py`)

- Perte : `dice_weight × (1 − Dice doux) + (1 − dice_weight) × BCE`.
- Métriques par image, puis moyenne :
  - `dice`, `iou` : toutes images ; une image négative prédite vide vaut 1 ;
  - `dice_positive`, `iou_positive` : images avec pneumothorax seulement ;
  - `negative_empty_rate` : part des images négatives sans faux positif ;
  - `positive_detected_rate` : part des images positives où au moins un pixel
    est prédit ;
  - `surface_mae` : erreur absolue moyenne entre surface prédite et surface de
    référence, en points de pourcentage.

## Commandes

```powershell
# Tests (sans dataset)
python -m pytest tests/vision/test_segmentation.py -q

# Essai rapide de la chaîne complète (quelques batches)
python -m src.vision.pipelines.train_segmentation_anas --max-batches 5

# Entraînement complet
python -m src.vision.pipelines.train_segmentation_anas

# Export des masques prédits (validation) pour inspection
python -m src.vision.pipelines.export_segmentation_masks
```

## Sorties (non versionnées)

```text
models/segmentation/unet_resnet18_best.pt
artifacts/vision/segmentation/history.json
artifacts/vision/segmentation/training_curves.png
artifacts/vision/segmentation/predictions/   *_overlay.png, *_mask.png, predictions.csv
```

## Suite prévue

- Sprint 5 : comparer Dice/BCE/combinaisons, régler le seuil du masque sur la
  validation, étudier les petites zones, ajouter des augmentations
  géométriques synchronisées image/masque.
- Sprint 6 : évaluation unique sur le test (Dice, IoU, surface 2D) et
  comparaison avec la régression.
