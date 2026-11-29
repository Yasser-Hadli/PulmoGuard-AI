# Notebooks vision

Ces notebooks expliquent le pipeline sans remplacer le code réutilisable de
`src/vision/` :

1. `01_preprocessing_step_by_step.ipynb` : DICOM, normalisation, RLE, masque,
   redimensionnement et superposition ;
2. `02_audit_and_splits.ipynb` : audit des anomalies et partitions ;
3. `03_classification_dataloader.ipynb` : batch de classification et passe avant
   ResNet18, sans entraînement.

Configurer d'abord les variables `VISION_*` dans l'environnement ou `.env`,
puis démarrer Jupyter depuis la racine du dépôt :

```bash
python -m jupyter lab
```

Les cellules sont volontairement non exécutées dans Git afin de ne pas
versionner de données médicales ni d'identifiants d'images.
