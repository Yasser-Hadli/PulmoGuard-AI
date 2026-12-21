# PulmoGuard AI

PulmoGuard AI est un projet académique sur le pneumothorax. Il réunit une chaîne d’analyse de radiographies thoraciques et un assistant documentaire fondé sur les recommandations BTS 2023. La démonstration vision permet de comparer les versions d’un modèle sur une même radiographie et d’afficher son annotation de référence.

## Application PulmoGuard

L’application cible est un site web local React/TypeScript avec FastAPI. L’implémentation est décrite dans le [plan de mise en œuvre](README_IMPLEMENTATION.md). Le [guide agentique](README_AGENTIC.md) décrit le routage des messages et les appels aux modèles, au RAG et à Ollama distant.

## Lancer la démonstration vision existante

Prérequis : Python 3.11, Git LFS et le dataset SIIM–ACR au format DICOM. Placer `dicom-images-train/` et `train-rle.csv` dans le dossier indiqué par `VISION_DATASET_DIR`.

```bash
git lfs install
git lfs pull
python3.11 -m venv .venv-vision
source .venv-vision/bin/activate
python -m pip install -r vision/requirements-demo.txt
export VISION_DATASET_DIR="$HOME/Datasets/pulmoguard-vision"
python -m src.vision.pipelines.prepare_data --skip-regression-targets
python -m streamlit run vision/streamlit_app.py --server.address 127.0.0.1 --server.port 8502
```

Ouvrir [Streamlit](http://127.0.0.1:8502). Le mode **Jeu de test** permet de choisir une radiographie annotée et de comparer les scores, les masques et les estimations de surface. Le mode d’import accepte un DICOM. Les modèles et les seuils de la démonstration sont déclarés dans le [manifeste des checkpoints](vision/demo_release.json).

## Dataset et préparation

Le dataset **SIIM–ACR Pneumothorax Segmentation** contient **10 675 radiographies** dans le corpus annoté utilisé ici. Le CSV associe chaque identifiant d’image à une annotation RLE. Une valeur `-1` correspond à une radio négative. Les annotations multiples d’une même radio sont fusionnées en un masque binaire. Les partitions sont stratifiées par classe et générées avec la graine 42.

| Partition | Radios | Positives | Négatives |
|---|---:|---:|---:|
| Train | 7 472 | 1 665 | 5 807 |
| Validation | 1 601 | 357 | 1 244 |
| Test interne | 1 602 | 357 | 1 245 |

La préparation convertit les DICOM en images monochromes normalisées. Le redimensionnement préserve les proportions. Pour les transformations géométriques, la radio et le masque partagent le même angle, le même centre et le même cadre. Le masque utilise l’interpolation au plus proche voisin pour rester binaire. CLAHE modifie le contraste local et conserve les coordonnées du masque.

| Export du train | Composition | Utilisé par |
|---|---|---|
| CLAHE et géométrie partielle | 7 472 PNG, dont 5 230 CLAHE seuls et 2 242 avec rotation et zoom en plus | Classification V4 |
| CLAHE et copies tournées | 14 944 PNG, une version CLAHE seule et une version tournée de 1° à 5° par radio source | Classification V5 et U-Net V5 |
| CLAHE seul | Les 7 472 PNG non tournés du deuxième export | U-Net V6 |

Les exports contiennent les PNG et leurs masques. Chaque variante reste liée à sa radio source et toutes les variantes proviennent du train. Les deux exports sont stockés à côté du dossier des DICOM. Le deuxième génère également le manifeste CLAHE seul utilisé par U-Net V6.

```bash
python -m src.vision.pipelines.export_augmented_train \
  --output "$HOME/Datasets/pulmoguard-train-clahe-v1"

python -m src.vision.pipelines.export_augmented_train --paired-rotation \
  --output "$HOME/Datasets/pulmoguard-train-clahe-rotation-pairs"
```

## Modèles vision

### Classification par ResNet18

Le classifieur reçoit une radio en niveaux de gris et produit un score de présence du pneumothorax. La première couche du ResNet18 préentraîné sur ImageNet est adaptée à un canal. La perte binaire pondère les cas positifs selon le déséquilibre du train. Le meilleur checkpoint est choisi selon le ROC-AUC de validation. La décision affichée dépend ensuite du seuil configuré pour la version choisie.

| Version | Entraînement |
|---|---|
| [V1](configs/classification.yaml) | Référence à 256 × 256 avec augmentation d’intensité |
| [V2](configs/classification_v2.yaml) | Augmentation géométrique et photométrique, entraînement de la tête puis dégel du réseau |
| [V3A](configs/classification_v3a.yaml) | Entrée 384 × 384 avec augmentation d’intensité |
| [V3B](configs/classification_v3b.yaml) | Entrée 384 × 384 et CLAHE en ligne sur 30 % des chargements |
| [V4](configs/classification_v4.yaml) | Premier export PNG avec CLAHE sur chaque radio et rotation plus zoom sur une partie |
| [V5](configs/classification_v5.yaml) | Deuxième export PNG avec une copie tournée par radio |
| [V7a](configs/classification_v7a.yaml) | Train augmenté V7a : original et trois copies transformées par radio (29 888 images, 22 % de malades) |
| [V7b](configs/classification_v7b.yaml) | Train augmenté V7b : six copies par radio malade (34 883 images, 33 % de malades) |
| [V8](configs/classification_v8.yaml) | Train V7b, dropout 0,5, weight decay 0,01, taux 3e-5 et label smoothing 0,05 |

**V8 est la référence de classification.** Sur le test, son ROC-AUC vaut 0,917 contre 0,901 pour V3B (IC 95 % du gain : +0,002 ; +0,029). La démonstration utilise le seuil de dépistage 0,1265, fixé pour 90 % de sensibilité en validation : sur le test, 86,6 % de sensibilité et 84,1 % de spécificité. V3B, référence précédente, produit à 80,1 % de rappel en validation 134 fausses alertes, contre 218 pour V4 et 187 pour V5. [Rapport V7/V8/V9](docs/vision_v7_rapport.md)

### Segmentation par U-Net

Le segmenter attribue un score à chaque pixel. Les connexions entre l’encodeur et le décodeur aident à retrouver les détails spatiaux. Le seuil transforme les scores en masque binaire et le filtre de taille supprime les petites composantes connexes. Les métriques comprennent le Dice et l’IoU sur les radios positives, le Dice des petites zones et le nombre de masques prédits sur les radios négatives.

| Version | Architecture et entraînement |
|---|---|
| [V1](configs/segmentation_v1.yaml) | U-Net simple à 256 × 256, perte BCE + Dice |
| [V2](configs/segmentation_v2.yaml) | U-Net simple à 384 × 384, perte BCE + Dice |
| [V3](configs/segmentation_v3.yaml) | U-Net simple à 256 × 256, perte BCE + Tversky |
| [V4](configs/segmentation_v4.yaml) | Encodeur ResNet18 préentraîné, entrée 256 × 256, perte BCE + Dice |
| [V5](configs/segmentation_v5.yaml) | Architecture V4 entraînée sur les 14 944 PNG et masques du deuxième export |
| [V6](configs/segmentation_v6.yaml) | Architecture V4 entraînée sur les 7 472 PNG et masques CLAHE seuls |
| [V7a2](configs/segmentation_v7a2.yaml) | Architecture V4 entraînée sur le train augmenté V7a, taux 1e-4 |
| [V9](configs/segmentation_v9.yaml) | V7a2 avec le terme Dice calculé sur les radios positives seulement, ce qui évite l'effondrement vers des masques vides |

**U-Net V9 filtré par V8 est la référence de segmentation.** Le masque V9 est masqué lorsque le score V8 est inférieur à 0,0555. Sur le test, au seuil 0,30 avec 128 pixels minimum, le Dice sur les positifs vaut 0,464 contre 0,361 pour V4, avec un masque sur 413 radios négatives contre 773 pour V4, et 24 positifs sans masque contre 25. [Rapport V7/V8/V9](docs/vision_v7_rapport.md)

**U-Net V4 était la référence précédente.** Au même seuil de 0,30 et avec un minimum de 128 pixels par composante sur une grille 384 × 384, le Dice sur les positifs du test vaut 0,361 pour V4, 0,200 pour V5 et 0,296 pour V6. V6 produit moins de masques sur des radios négatives que V4, avec davantage de cas positifs laissés sans masque. Le [rapport comparatif](output/pdf/PulmoGuard_Resume_datasets_CLAHE.pdf) présente les matrices de confusion et les résultats de validation et de test.

### Régression de surface

Le régresseur utilise un ResNet18 dont la tête prédit directement la part de la radiographie couverte par la région annotée. Sa cible est exprimée en pourcentage de la **projection radiographique en deux dimensions**. La démonstration affiche aussi la surface calculée à partir du masque prédit par U-Net.

| Version | Entraînement |
|---|---|
| [V1](configs/regression_v1.yaml) | Initialisation à partir du classifieur V3B, encodeur gelé et entraînement de la tête de régression |
| [V2](configs/regression_v2.yaml) | Reprise de V1 et ajustement de la dernière couche résiduelle avec un taux d’apprentissage distinct |
| [V7b](configs/regression_v7b.yaml) · [V7b_ft](configs/regression_v7b_ft.yaml) | Recette V1 puis V2, entraînée sur le train augmenté V7b |

**Le régresseur V7b_ft est utilisé dans la démonstration.** Sur le test, son erreur équilibrée vaut 0,432 point contre 0,468 pour V2 (IC 95 % du gain : +0,012 ; +0,062). La préparation des cibles de régression se lance avec `python -m src.vision.pipelines.prepare_data` ou `python -m src.vision.data.regression_targets`.

## Assistant documentaire

Le RAG indexe huit PDF BTS 2023 sur les maladies pleurales et le pneumothorax. Les documents sont extraits avec Docling, puis recherchés dans Qdrant avec une combinaison de similarité sémantique BGE-M3 et de recherche lexicale BM25. La fusion des résultats, le reclassement Jina et la sélection des passages précèdent la génération d’une réponse citée avec Ollama. Les services sont lancés via Docker Compose. [Démarrage et commandes du RAG](README_RAG.md) · [Architecture RAG](docs/rag_architecture.md)

## Architecture agentique

[Workflow LangGraph, agents, prompts et configuration MCP](README_AGENTIC.md) · [Plan de mise en œuvre de l’application locale](README_IMPLEMENTATION.md)

## Organisation et reproduction

- `configs/` contient les réglages par version. Les points d’entrée d’entraînement sont `train_classification`, `train_segmentation` et `train_regression` dans `src.vision.pipelines`. Chaque module accepte `--config`.
- `src/vision/` contient le chargement des données, les modèles et les pipelines d’entraînement, de validation et de test.
- `vision/` contient la démonstration et ses dépendances. Le dossier `models/` contient les checkpoints sélectionnés, distribués via Git LFS.
- `src/rag/` et `data/rag/` contiennent le pipeline documentaire et son corpus. Les DICOM et les exports vision sont gardés dans le dossier local du dataset. Les résultats d’exécution sont écrits sous `artifacts/vision/`.

Les commandes d’évaluation sont documentées dans le [guide d’entraînement vision](docs/vision_training.md). Le [guide de la démonstration](vision/DEMO.md) décrit l’interface et les exemples. Les [notebooks vision](notebooks/vision/README.md) illustrent le prétraitement.
