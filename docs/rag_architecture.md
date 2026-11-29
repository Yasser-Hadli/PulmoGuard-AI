# Architecture RAG — PulmoGuard AI

## Vue d'ensemble

```mermaid
flowchart LR
  subgraph ING[Ingestion et indexation]
    A[8 PDF BTS 2023] --> B[Docling\nrepli pypdf]
    B --> C[Nettoyage + pages + sections]
    C --> D[Chunking 220 mots\noverlap 40]
    D --> E[BGE-M3 via Ollama\n1024 dimensions]
    D --> F[Texte + métadonnées]
    E --> G[(Qdrant 1.20)]
    F --> G
  end

  subgraph RET[Question et recherche]
    Q[Question utilisateur] --> N[Query intelligence\nnormalisation, entités, reformulations]
    N --> DS[Recherche dense\nBGE-M3]
    N --> LS[Recherche lexicale\nBM25 natif Qdrant]
    DS --> RRF[Fusion RRF]
    LS --> RRF
    RRF --> JR[Jina reranker\nmultilingue]
    JR --> MMR[MMR\ndiversité/dédoublonnage]
    MMR --> K[Top-k passages\npages + sources]
    K --> L[Qwen 3.5 via Ollama\nréponse citée et contrainte]
  end

  G --> DS
  G --> LS
```

## Méthodes choisies

- **Extraction :** Docling conserve la structure des PDF et les tableaux. Un repli `pypdf` garantit que le corpus textuel reste indexable si Docling échoue.
- **Chunking :** découpage par page et section, cible de 220 mots, chevauchement de 40 mots. Les métadonnées (document, page, section, URL, hash) restent attachées à chaque chunk.
- **BGE-M3 :** embeddings multilingues denses, servis localement par Ollama ; le français de la question peut retrouver les recommandations anglaises.
- **BM25 :** score lexical natif de Qdrant sur le champ `text`, utile pour les termes précis (VATS, thoracotomy, pleurodesis, etc.).
- **Recherche hybride :** BGE-M3 et BM25 sont lancés en parallèle.
- **RRF :** Reciprocal Rank Fusion combine les classements sans exiger que les scores dense et lexical soient sur la même échelle.
- **Jina reranker :** cross-encoder multilingue appliqué aux candidats fusionnés pour réordonner selon la relation question-passage.
- **Filtrage documentaire :** pénalisation explicable des bibliographies et gabarits méthodologiques GRADE, qui peuvent répéter les termes de la question sans fournir une recommandation clinique.
- **MMR :** sélection finale avec `lambda=0,90`, privilégiant la pertinence tout en évitant plusieurs extraits quasi identiques.
- **Génération :** Qwen 3.5 reçoit seulement les passages retenus, doit citer `[S1]`, `[S2]` et déclarer quand le contexte est insuffisant.

> Dans la demande, « BMW3 » est interprété comme **BGE-M3**, conformément au schéma fourni.

## Services Docker

| Service | Port | Rôle |
|---|---:|---|
| `qdrant` | 6333 | vecteurs, métadonnées, index BM25 et fusion RRF |
| `rag-api` | 8000 | ingestion, recherche, reranking et génération |
| `rag-ui` | 8501 | interface de test Streamlit |
| Ollama hôte | 11434 | BGE-M3 et Qwen 3.5 |
