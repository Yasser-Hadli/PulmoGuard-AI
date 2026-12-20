# Architecture multi-agent et agentique — PulmoGuard AI

## Principe de latence

Une architecture multi-agent ne doit pas appeler plusieurs LLM à chaque question. Chaque agent a un contrat limité et les agents coûteux sont conditionnels. Le chemin nominal ne comporte qu'un agent de routage rapide, un tool RAG et un agent de réponse.

```mermaid
flowchart LR
  U[Utilisateur] --> O[Orchestrateur borné]
  O --> QI[Query Intelligence Agent\nracine]
  QI -->|requête claire: fast path| PLAN[QueryPlan typé]
  QI -.->|ambiguïté uniquement| QL[Qwen Query Tool]
  QL --> PLAN

  PLAN --> RT{{RAG Search Tool}}
  RT --> D[BGE-M3 dense]
  RT --> B[BM25 lexical]
  D --> RRF[RRF dans Qdrant]
  B --> RRF
  RRF --> JR[Jina reranker\n10 candidats, 384 tokens]
  JR --> M[Filtrage + MMR]

  M --> AA[Answer Agent\nLlama 3, contexte borné]
  AA --> C[Réponse citée]

  M -.->|preuve insuffisante, futur| VA[Evidence Verifier Agent]
  VA -.->|une relance maximum| RT
```

## Agents en ligne

### 1. Query Intelligence Agent — racine

Contrat de sortie `QueryPlan` :

- requête normalisée ;
- intention et entités ;
- mode de recherche ;
- route/tool à appeler ;
- stratégie `fast_path` ou `llm_fallback` ;
- score de confiance.

Le fast path emploie un lexique médical français/anglais et prend environ une milliseconde. Qwen n'est appelé que si la confiance déterministe est inférieure à 0,80.

### 2. Answer Agent

Il ne peut pas effectuer de recherche. Il reçoit uniquement les passages sélectionnés par le RAG Tool. Llama 3 répond en français en 140 mots maximum et chaque phrase factuelle doit se terminer par les identifiants `[S1]`, `[S2]`, etc. Qwen reste réservé au secours de Query Intelligence pour ne pas ralentir le chemin nominal.

### 3. Evidence Verifier Agent — prochaine étape

Agent conditionnel, à ne pas appeler sur le chemin nominal. Il vérifiera la couverture des citations et pourra demander une seule seconde recherche si les preuves sont insuffisantes ou contradictoires.

## Tool RAG

Le tool `rag_search` est indépendant des agents et possède un schéma de fonction JSON. Il est accessible via :

- `GET /tools` : découverte du schéma ;
- `GET /architecture` : registre observable des agents, modèles et réglages ;
- `POST /tools/rag-search` : exécution ;
- `POST /agent/query-plan` : inspection du plan de la racine.

Sa sortie contient les passages, métadonnées, scores, trace des agents et temps de chaque étape.

## Parallélisme

La recherche hybride est envoyée à Qdrant sous forme de deux `prefetch` dans la même requête composite : branche dense BGE-M3 et branche BM25, puis fusion RRF côté Qdrant. L'orchestrateur l'indique par `hybrid_execution=qdrant_prefetch_parallel`.

Les agents Query Intelligence et Answer ne doivent pas être lancés en parallèle : la première étape produit le plan de recherche et la dernière dépend des preuves récupérées. Lancer tous les agents simultanément augmenterait le coût et produirait des réponses sans contexte.

## Budget de travail borné

- Query Intelligence : fast path par défaut, un appel LLM maximum si ambigu.
- Recherche : 10 candidats par défaut.
- Reranking : 10 couples question/passage, longueur maximale 384 tokens.
- Sélection : 4 passages finaux, MMR `lambda=0,90`.
- Génération : 320 tokens maximum, réponse demandée en 140 mots.
- Boucle corrective future : une relance maximum.

## Mesures de performance

Sur les 10 questions de validation, la configuration rapide conserve `Hit@4 = 100 %` et `MRR@4 = 0,883`. Une recherche chaude prend habituellement 2,5 à 3,1 s, principalement dans le reranker Jina sur CPU. Selon l'état des modèles Ollama, les retests bout en bout ont donné environ 4,9 à 6,6 s jusqu'au premier token et 8,5 à 9,2 s jusqu'à la réponse complète. Les premiers appels après redémarrage restent plus longs à cause du chargement des modèles.

## Parcours documentaire avec LangGraph

`POST /graph/ask` exécute le graphe documentaire. Le champ `question` est requis.
`doc_id` fixe le périmètre de la recherche. `page` cible une page du PDF extrait.
Le Planner reconnaît aussi les mentions explicites comme « annexe A3 » ou « page 2 ».
Utiliser `generate_answer: false` pour consulter les passages directement.

```bash
curl --json '{
  "question": "Quels passages abordent la fuite d’air persistante dans l’annexe A3 ?",
  "use_query_intelligence": false
}' http://localhost:8000/graph/ask
```

Le port est celui du service API. La route est également visible dans Swagger
sur `/docs`. L’option `use_query_intelligence: false` garde la normalisation
déterministe et évite la reformulation optionnelle par le LLM.

```mermaid
flowchart TD
    start([START]) --> plan[Planner]
    plan -->|Recherche| rag[Outil RAG]
    plan -->|Page connue| page[Lecture de page]
    plan -->|Référence ambiguë| finish[Réponse API]
    rag --> build[Evidence Builder]
    page --> build
    build -->|Passages à synthétiser| generate[Answer Agent]
    build -->|Aucun passage, recherche à réparer| repair[Evidence Repairer]
    build -->|Consultation directe ou épuisement| finish
    generate --> validate[Validation des citations]
    validate -->|Citations valides ou essai épuisé| finish
    validate -->|Citations invalides, premier essai| repair
    repair -->|Recherche reformulée| rag
    repair -->|Nouvelle génération| generate
    finish --> endnode([END])
```

- `retrieval_attempts` indique les passages retournés par le RAG après classement, ou par la lecture directe.
- `selected_passages` contient la sélection dédupliquée retenue par l’Evidence Builder.
- `generation_attempts[].context` contient le texte exact transmis à Ollama, dans l’ordre des références `S1`, `S2`, etc. Ce tableau est vide en mode consultation directe.
- `cited_passages` associe les références présentes dans la réponse finale à leurs extraits et pages. La validation des identifiants ne mesure pas si chaque extrait soutient sémantiquement la phrase.
- `trace` donne le nom et le temps d’exécution de chaque nœud.

L’Evidence Repairer dispose d’un seul essai par requête. Il conserve le filtre documentaire lors d’une nouvelle recherche. Lorsqu’une génération cite une source inconnue ou omet les citations, il redemande une réponse à partir des mêmes extraits.
