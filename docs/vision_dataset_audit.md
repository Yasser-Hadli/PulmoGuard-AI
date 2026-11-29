# Audit du dataset vision

L'audit est produit par :

```bash
python -m src.vision.audit_dataset
```

Il vérifie les annotations RLE, les correspondances DICOM, les doublons, les
dimensions, l'interprétation photométrique et le décodage des pixels. Chaque
anomalie technique est enregistrée dans :

```text
artifacts/vision/audit/dataset_audit.json
artifacts/vision/audit/dataset_audit.md
```

Le rapport ne sauvegarde pas de valeur `PatientID` ou `StudyInstanceUID`. Il ne
constitue pas une validation clinique des annotations.
