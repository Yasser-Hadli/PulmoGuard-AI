# MCP documentaire · Contrat d’intégration

[documentary.example.json](documentary.example.json) est un exemple de configuration du **futur client PulmoGuard**. Le module `src.rag.mcp_server` et le chargement des profils restent à implémenter. La configuration est interne à l’application et ses champs doivent être validés au chargement.

## Serveur et client

- Utiliser le SDK Python officiel. Épingler une version testée avec le client et laisser le SDK gérer la négociation et l’encodage du protocole.
- Pour `local_stdio`, le client lance le module avec le Python de l’environnement RAG. Le serveur écrit ses logs sur stderr. Pour `local_http`, le serveur local écoute sur `127.0.0.1:8010`, avec le chemin `/mcp`.
- Pour un déploiement distant, placer le serveur derrière HTTPS avec authentification, validation d’Origin et autorisation des appels. Séparer les identités du client MCP et des services en aval. Transmettre les secrets par l’environnement du déploiement.
- Le serveur reçoit uniquement la requête documentaire et ses paramètres. Le backend doit limiter les données personnelles susceptibles d’apparaître dans du texte libre avant l’appel. Les métadonnées patient et la radio ne sont pas des paramètres de ces outils.

## Contrats d’outils

| Outil | Arguments | Réponse structurée |
|---|---|---|
| `rag_search` | `query` non vide, `mode` parmi `hybrid`, `dense`, `bm25`, `doc_id` facultatif, `candidate_k` de 3 à 50, `top_k` de 1 à 12 et inférieur ou égal à `candidate_k` | `status`, `passages[]`, `timings_ms` |
| `read_document_page` | `doc_id` du catalogue, `page` entière à partir de 1 | `status`, `passages[]` avec la page ciblée |

Un passage expose `id`, `doc_id`, `title`, `page`, `section`, `text` et `source_url`. Les réponses utilisent `ok` ou `no_results`. Des arguments invalides ou un service indisponible sont signalés par une erreur d’outil. Les vecteurs et les prompts restent internes.

L’adaptateur MCP de recherche appelle `RAGSearchTool.run` avec un `QueryPlan` typé et validé. Le chemin REST actuel `/tools/rag-search` ne reçoit pas le filtre `doc_id`. Extraire la lecture de page vers une fonction partagée par le graphe et le serveur. Le serveur MCP n’appelle pas le graphe qui l’utilise, ce qui maintient une chaîne d’exécution sans récursion.

## Vérification après implémentation

1. Avec MCP Inspector, lister les outils puis appeler `rag_search` avec le filtre `bts_a3_air_leak_2023`. Tous les passages retournés doivent appartenir à cette annexe.
2. Lire la page 2 de l’annexe A3. Tester une page hors limites, un document inconnu et un résultat vide.
3. Lancer le même cas via LangGraph. Vérifier le filtre, le temps d’exécution, le contenu transmis et le comportement si le serveur MCP ne répond plus.
4. Tester qu’une clé d’argument inconnue est rejetée et qu’aucun vecteur ni paramètre de connexion n’apparaît dans la réponse.

[MCP Inspector](https://modelcontextprotocol.io/docs/tools/inspector) · [Spécification MCP](https://modelcontextprotocol.io/specification/latest)
