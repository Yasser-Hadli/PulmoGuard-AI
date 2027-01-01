    # Démonstration vision PulmoGuard

Depuis la racine, installer les dépendances dans l’environnement vision et lancer
Streamlit en local. Remplacer le chemin du dataset par le dossier qui contient
`dicom-images-train` et `train-rle.csv`.

```bash
git lfs pull
uv pip install --python .venv-vision/bin/python -r vision/requirements-demo.txt
export VISION_DATASET_DIR=/chemin/vers/pulmoguard-vision
.venv-vision/bin/python -m streamlit run vision/streamlit_app.py --server.address 127.0.0.1
```

Le fichier `vision/demo_release.json` fixe les checkpoints et leurs réglages.
La démo affiche la classification V8 (seuil de dépistage 0,1265, fixé pour 90 %
de sensibilité sur la validation), la segmentation U-Net V9 (seuil 0,30, filtre
128 pixels sur la grille 384 × 384) filtrée par V8, et la surface estimée par le
régresseur V7b_ft. Les modèles et leurs résultats sont décrits dans
[le rapport V7/V8/V9](../docs/vision_v7_rapport.md).

**Filtre du masque.** Le masque V9 est masqué lorsque le score V8 est inférieur
à 0,0555 (97 % de sensibilité sur la validation). La carte indique alors que la
zone proposée a été masquée, ce qui la distingue d’un masque vide. Ce seuil sert
uniquement au filtre : il est distinct du seuil de décision de la classification.
L’option « Masques bruts » de la barre latérale affiche le masque U-Net sans ce
filtre.

Dans la barre latérale, choisir les classifieurs V1 à V5, V3B ou V8, les U-Net V1
à V6 ou V9 et les régresseurs V1, V2 ou V7b_ft à comparer sur la même radio. Chaque
classifieur affiche la décision à son seuil de validation. La surface du masque est
affichée séparément pour chaque U-Net. L’option « Même seuil pour les U-Net »
applique le seuil 0,50 sans filtre de taille à toutes les versions sur la même grille.

L'option **Jeu de test** charge les radios de la partition interne depuis
`artifacts/vision/splits/test.csv`. On peut les filtrer par annotation, puis
choisir la radio à analyser. Les résultats sont affichés dans l’ordre
classification, segmentation et régression. Si le CSV est absent, préparer les
partitions avec `python -m src.vision.pipelines.prepare_data --skip-regression-targets`.

Présenter d’abord le négatif et le positif bien classés. Comparer ensuite le
masque prédit et la référence sur la petite zone. Montrer le cas raté par V3B et
détecté par V8, puis la radio saine dont la fausse zone est retirée par le filtre
V8 (cocher « Masques bruts » pour voir la zone retirée). Terminer par le positif
raté par V8 : le score est sous le seuil de décision, mais au-dessus du seuil du
filtre, donc le masque V9 reste affiché. Sur les exemples annotés, comparer les
deux estimations de surface à la référence RLE. Les exemples viennent de la
validation.

Les DICOM restent dans le dossier local. Les résultats d’évaluation sont
produits dans `artifacts/vision` et les checkpoints sont distribués via Git LFS.
