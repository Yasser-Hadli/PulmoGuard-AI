# Classification : préparation de l'entraînement

Le code prépare une baseline ResNet18 sans lancer automatiquement
l'entraînement. La configuration reproductible est dans :

```text
configs/classification.yaml
```

## Principes

- images en niveaux de gris, un canal ;
- poids ImageNet transférés vers la première convolution monochrome ;
- `BCEWithLogitsLoss` pondérée selon le train ;
- augmentation d'intensité seulement sur le train ;
- sélection du checkpoint sur la validation ;
- early stopping ;
- test final isolé dans une commande distincte.

## Commandes à exécuter ultérieurement

Préparation des données :

```bash
python -m src.vision.pipelines.prepare_data --skip-regression-targets
```

Entraînement, uniquement après validation de l'audit :

```bash
python -m src.vision.pipelines.train_classification --config configs/classification.yaml
```

Analyse du seuil sur la validation, avant l'évaluation finale :

```bash
python -m src.vision.pipelines.analyze_classification_thresholds \
  --config configs/classification.yaml
```

Cette commande génère les courbes ROC et précision-recall, un tableau des
seuils et une matrice de confusion dans
`artifacts/vision/classification/threshold_analysis/`. Par défaut, le seuil
qui maximise le F1 sur la validation est sélectionné. L'option
`--minimum-recall` permet d'imposer une sensibilité minimale.

Évaluation finale, une seule fois après sélection définitive du modèle :

```bash
python -m src.vision.pipelines.evaluate_classification \
  --config configs/classification.yaml
```

Les checkpoints sont écrits dans `models/` et les résultats dans `artifacts/`.
Les checkpoints de la démonstration sont distribués via Git LFS. Les autres
poids générés et les résultats d’exécution sont ignorés par Git.

## Classification V2

La configuration `configs/classification_v2.yaml` conserve ResNet18 afin de
mesurer l'effet des changements de régularisation par rapport à la baseline.
Elle ajoute :

- augmentation modérée de luminosité, contraste, rotation, translation et zoom ;
- dropout à `0.4` et weight decay à `0.001` ;
- entraînement de la tête seule pendant trois époques, puis dégel du backbone ;
- learning rate de fine-tuning distinct ;
- scheduler `ReduceLROnPlateau` piloté par la validation loss ;
- checkpoints séparés pour le meilleur ROC-AUC et la meilleure validation loss ;
- historique avec loss, ROC-AUC, recall, écart train/validation et learning rate.

Le code est préparé sans lancer automatiquement l'entraînement. La commande à
utiliser ultérieurement est :

```bash
python -m src.vision.pipelines.train_classification \
  --config configs/classification_v2.yaml
```
