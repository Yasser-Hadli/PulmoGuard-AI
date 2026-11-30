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

Évaluation finale, une seule fois après sélection définitive du modèle :

```bash
python -m src.vision.pipelines.evaluate_classification \
  --config configs/classification.yaml
```

Les poids et résultats sont écrits dans `models/` et `artifacts/`, tous deux
exclus du versionnement pour les fichiers générés.
