# Préparation des données vision

Le dataset SIIM-ACR reste hors du dépôt. Les chemins sont configurés avec :

```env
VISION_DATASET_DIR=/chemin/vers/le/dataset
VISION_DICOM_DIR=/chemin/vers/les/dicom
VISION_ANNOTATIONS_CSV=/chemin/vers/train-rle.csv
VISION_ARTIFACTS_DIR=/chemin/vers/les/resultats
```

La commande suivante enchaîne l'audit, la création des partitions,
l'illustration du prétraitement et les cibles de régression :

```bash
python -m src.vision.pipelines.prepare_data
```

Elle ne crée ni n'entraîne aucun modèle. Les partitions sont stratifiées avec
une graine fixe et le poids positif de classification est calculé uniquement à
partir du train.
