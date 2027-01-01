# Validation du RAG PulmoGuard AI

Date de validation : 23 novembre 2026.

## Corpus indexé

- 8 PDF officiels BTS 2023 consacrés au pneumothorax.
- 134 pages contrôlées.
- Extraction Docling réussie sur les 8 documents, sans repli `pypdf`.
- 548 chunks page/section après regroupement, sans identifiant dupliqué.
- 548 vecteurs BGE-M3 de 1 024 dimensions dans `pulmoguard_bts_2023`.
- Index lexical Qdrant BM25 actif sur le champ `text`.

## Évaluation de recherche

Jeu de test : 10 questions en français couvrant définition, prise en charge conservatrice et ambulatoire, facteurs de risque, fuite d'air persistante, chirurgie, opération, taille radiographique, vol et premier épisode.

| Pipeline | Hit@6 | MRR@6 |
|---|---:|---:|
| BM25 | 100 % | 0,692 |
| BGE-M3 dense | 100 % | 0,900 |
| Hybride BGE-M3 + BM25 + RRF | 100 % | 0,817 |
| Hybride + Jina + MMR | 100 % | 0,883 |

Le reranking améliore le classement réciproque moyen de l'hybride brut de 0,817 à 0,883. Le mode hybride reste le mode par défaut : il combine la robustesse sémantique multilingue de BGE-M3 avec la précision lexicale de BM25 pour les termes médicaux exacts.

La configuration de production rapide a ensuite été retestée avec 10 candidats, un reranking Jina limité à 384 tokens et 4 passages finaux : `Hit@4 = 100 %`, `MRR@4 = 0,883`. La réduction de latence n'a donc pas dégradé ces deux mesures sur le jeu de validation.

## Évaluation du chat après ajout des agents (1er janvier 2027)

Jeu principal : `data/rag/eval/chat_questions.json`, 40 questions en français, dont 26 documentaires. Jeu de contrôle : `chat_questions_control.json`, 10 questions documentaires écrites après les réglages et non utilisées pour les faire. Les essais ont été faits sur processeur avec `qwen3:4b-instruct-2507-q4_K_M`, sans MCP ni Docker, avec des délais allongés.

| Mesure | Avant | Après |
|---|---:|---:|
| Bons agents choisis, 40 questions | 30 | 40 |
| Bons agents choisis avec les règles seules, 40 questions | 30 | 38 |
| Passage attendu parmi les 5 premiers, 23 questions documentaires sans historique | 20 | 23 |
| Passage attendu parmi les 5 premiers, 10 questions de contrôle | 9 | 9 |
| Réponse rédigée avec citations, 12 premières questions documentaires | 9 | 12 |

Lecture des 12 réponses. Avant, trois questions médicales étaient envoyées à l’agent vision et ne recevaient aucune réponse documentaire. La question sur les critères de haut risque recevait le score RAPID, qui concerne l’infection pleurale. La prise en charge ambulatoire était annoncée comme non recommandée, alors que le guide la recommande sous conditions pour le pneumothorax spontané primaire. Après, ces réponses sont corrigées, sauf celle sur le haut risque : le chat indique que les passages ne donnent pas la liste des critères. Le vérificateur émet une alerte sur une réponse et des nuances sur six.

Ces chiffres restent indicatifs. Les 40 questions ont servi à régler le routage et la recherche, et un mot attendu dans un passage ne prouve pas que la réponse est juste. Le jeu de contrôle ne montre pas de gain. Sa question manquée porte sur la mucoviscidose, dont la traduction n’est pas dans le lexique. L’arbre décisionnel du guide est une image dans les PDF et son contenu n’est pas indexé.

```bash
python scripts/evaluate_chat.py routing
python scripts/evaluate_chat.py answers --output resultats.json
```

## Retests et corrections effectuées

1. Désactivation de l'OCR Docling sur les PDF déjà textuels, tout en conservant l'analyse de structure et des tableaux.
2. Réutilisation d'une seule instance Docling pour éviter de dupliquer le modèle en mémoire.
3. Conversion des hashes de chunks en UUID déterministes acceptés par Qdrant.
4. Regroupement des paragraphes par section : 698 petits chunks initiaux ont été ramenés à 548 chunks plus cohérents.
5. Fixation de Transformers 4.57.3 pour la compatibilité avec Jina Reranker v2.
6. Réglage MMR de 0,75 à 0,90 après qu'un passage trop divers mais hors sujet a été sélectionné.
7. Pénalisation explicable des bibliographies et gabarits méthodologiques GRADE après le reranking.
8. Désactivation du raisonnement interne Qwen pour la normalisation JSON, faisant passer la manipulation de requête d'un timeout à moins d'une seconde.
9. Ajout d'un glossaire de génération pour traduire correctement « autologous blood pleurodesis » en « pleurodèse par sang autologue ».
10. Ajout d'un garde-fou terminologique distinguant explicitement VATS, thoracotomie et pleurodèse par sang autologue après un test ciblé de synthèse.

## Test fonctionnel final

Question testée : « Dans quels cas une prise en charge conservatrice peut-elle être envisagée ? »

- Requête normalisée : `When is conservative management indicated?`
- Résultat principal : recommandation BTS, page 9.
- Deuxième résultat : résumé BTS, page 2.
- Réponse générée en français avec citations `[S1]` à `[S6]`.
- Interface Streamlit vérifiée avec les cinq étapes actives.

## Limites

- Ce prototype est un outil documentaire et non un dispositif médical.
- Les 10 questions mesurent la récupération documentaire, pas l'exactitude clinique exhaustive.
- Jina Reranker v2 est distribué sous licence CC-BY-NC-4.0 pour la recherche et l'évaluation ; un usage commercial nécessite une solution/licence adaptée.
