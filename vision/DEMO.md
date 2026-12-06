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
La démo affiche la classification V3B (seuil 0,6291), la segmentation U-Net V4
(seuil 0,30, filtre 128 pixels sur la grille 384 × 384) et la surface estimée par
le régresseur V2. La surface du masque est affichée séparément.

Présenter d’abord le négatif et le positif bien classés. Comparer ensuite le
masque prédit et la référence sur la petite zone. Terminer par le positif raté
par le classifieur : les deux autres modèles traitent aussi cette radio. Sur les
exemples annotés, comparer les deux estimations de surface à la référence RLE.

Les DICOM restent dans le dossier local. Les résultats d’évaluation sont
produits dans `artifacts/vision` et les checkpoints sont distribués via Git LFS.
