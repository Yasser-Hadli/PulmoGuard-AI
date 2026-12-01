# Démonstration vision PulmoGuard

Depuis la racine, installer les dépendances dans l’environnement vision et lancer
Streamlit en local. Remplacer le chemin du dataset par le dossier qui contient
`dicom-images-train` et `train-rle.csv`.

```bash
uv pip install --python .venv-vision/bin/python -r vision/requirements-demo.txt
export VISION_DATASET_DIR=/chemin/vers/pulmoguard-vision
.venv-vision/bin/python -m streamlit run vision/streamlit_app.py --server.address 127.0.0.1
```

Dans la démo, montrer le score et le seuil sur le négatif et le positif bien
classés. Puis comparer le masque prédit et la référence sur la petite zone.
Terminer par le positif raté. La segmentation reçoit aussi cette image, ce qui
permet de montrer que les deux prédictions sont indépendantes.

Les DICOM restent dans le dossier local. Les résultats d’évaluation sont
produits dans `artifacts/vision` et les checkpoints sont distribués via Git LFS.
