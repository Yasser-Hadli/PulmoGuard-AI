# Architecture Docker

Le fichier `docker-compose.yml` orchestre plusieurs services spécialisés :

- `qdrant` : stockage vectoriel persistant ;
- `rag-api` : recherche hybride, agents et génération ;
- `rag-ui` : interface Streamlit ;
- `vision-training` : environnement PyTorch, désactivé par défaut.

Le lancement standard ne démarre pas l'entraînement :

```bash
docker compose up qdrant rag-api rag-ui
```

Le service vision appartient au profil explicite `training`. Lorsque le dataset
et l'audit auront été validés, son lancement devra être demandé volontairement :

```bash
docker compose --profile training run --rm vision-training
```

Le dataset est monté en lecture seule. Les checkpoints et artefacts sont écrits
dans les dossiers locaux `models/` et `artifacts/`.
