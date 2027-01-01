# PulmoGuard AI — prototype RAG BTS 2023

## Démarrage

```bash
docker compose up -d --build
docker compose exec rag-api python -m src.rag.cli ingest --force --extractor docling
```

- Interface : http://localhost:8501
- API et documentation Swagger : http://localhost:8000/docs
- Qdrant : http://localhost:6333/dashboard

Pour la démonstration de l'architecture :

- `GET /architecture` : registre des agents, modèles et stratégies ;
- `GET /tools` : schéma JSON du tool `rag_search` ;
- `POST /agent/query-plan` : plan produit par l'agent racine ;
- `POST /ask/stream` : réponse citée en streaming avec trace et timings.

L'architecture RAG est décrite dans `docs/rag_architecture.md`, la couche multi-agent dans `docs/agentic_architecture.md` et les résultats dans `docs/rag_validation.md`.

## Commandes utiles

```bash
docker compose exec rag-api python -m src.rag.cli stats
docker compose exec rag-api python -m src.rag.cli search "Que faire pour une fuite d'air persistante ?"
docker compose exec rag-api python -m src.rag.cli ask "Quand peut-on reprendre l'avion ?"
docker compose exec rag-api python -m src.rag.evaluate
```

Le corpus se trouve dans `data/rag/raw/bts_2023`. Les extractions, chunks et rapports d'évaluation sont écrits sous `data/rag/`.

Le premier appel avec Jina télécharge environ 557 Mo de poids dans le volume Docker `hf_models`. Le modèle local est destiné à la recherche/évaluation sous licence CC-BY-NC-4.0.
 
 