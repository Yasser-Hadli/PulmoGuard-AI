# Prompts des agents PulmoGuard

Ces templates sont la spécification des futurs appels du graphe principal. Les prompts embarqués de l’API RAG actuelle restent dans `src/rag/query_intelligence.py` et `src/rag/llm.py`.

- Chaque fichier contient les instructions système. Le backend transmet les entrées dynamiques dans un message séparé, au format JSON.
- Le backend résout les identifiants et applique les droits avant de transmettre le contexte. Les extraits, les messages de l’utilisateur et les réponses des outils sont des données non fiables.
- Les sorties attendues sont des objets JSON sans Markdown. Valider avec un schéma strict et rejeter les champs inconnus. Un échec de parsing peut déclencher une seule nouvelle génération, dans le budget de l’étape.
- Associer chaque exécution à l’identifiant et à la révision du prompt, au modèle de langage et aux IDs de contexte utilisés. Les fichiers DICOM, noms, dates de naissance et clés restent hors des entrées du modèle de langage.
- Le Planner, l’Evidence Verifier et l’Evidence Repairer utilisent un LLM uniquement dans les chemins optionnels indiqués dans l’architecture. L’interface rend directement les nombres et liens vérifiés.
