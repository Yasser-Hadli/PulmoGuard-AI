# PulmoGuard AI

PulmoGuard AI regroupe deux pipelines indépendants mais intégrables :

- un RAG médical basé sur les recommandations BTS 2023 ;
- une chaîne de préparation et d'entraînement vision pour le dataset SIIM-ACR.

La branche `SAIF-RAG` prépare le code, les tests, les configurations et les
conteneurs. Aucun poids de modèle n'est versionné et le dataset DICOM reste
externe au dépôt.

## Structure

```text
configs/            configurations reproductibles
data/rag/           corpus documentaire du RAG
docs/               architecture et rapports techniques
models/             destinations des checkpoints générés
rag/                image Docker du RAG
src/rag/            pipeline RAG et agents
src/vision/         préparation des données et modèles vision
tests/              tests unitaires RAG et vision
vision/             dépendances et image Docker vision
```

Consultez `README_RAG.md` pour le RAG et `docs/vision_training.md` pour la
préparation de la classification.

## Préparer la classification sans l'entraîner

```bash
python -m src.vision.pipelines.prepare_data --skip-regression-targets
python -m src.vision.validation.readiness
```

Ces commandes auditent les données et vérifient le pipeline. La commande
`train_classification` reste volontairement séparée.

## Visualiser le prétraitement

Les notebooks pédagogiques sont disponibles dans `notebooks/vision/`. Ils
montrent chaque transformation séparément et n'exécutent aucun entraînement.
