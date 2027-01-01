# PulmoGuard AI · Architecture agentique

PulmoGuard est un prototype académique organisé par dossier et par conversation. L’ajout ou la sélection d’une radiographie DICOM lance **classification, segmentation et régression** sur le même examen. L’utilisateur peut ensuite explorer les résultats dans le chat ou poser une question documentaire sur les huit PDF BTS 2023.

**État du projet.** Le parcours documentaire LangGraph est disponible via `POST /graph/ask`. Les inférences vision existent dans la démonstration. Le graphe du chatbot, le stockage des dossiers et examens, le service vision et le point d’entrée MCP stdio sont disponibles dans le backend local. Les fichiers de prompts et de configuration fournis ici spécifient leurs contrats. [Graphe documentaire](src/rag/document_graph.py) · [API RAG](src/rag/api.py) · [Inférence vision](src/vision/pipelines/vision_demo.py)

## 1. Deux circuits déclenchés par le site web

L’interface est un **site web local React/TypeScript (Vite)**, servi sur le Mac avec FastAPI. PostgreSQL stocke les dossiers, les fils et les sorties. Les DICOM et aperçus restent sur le Mac. Qdrant indexe les PDF BTS. Le desktop exécute Ollama, appelé uniquement par le backend via Tailscale. [Plan de mise en œuvre](README_IMPLEMENTATION.md)

L’interface envoie un événement explicite. **Importer ou sélectionner une radio appelle le service vision directement**. Envoyer un message appelle le traitement du chat. Un bouton comme « Voir le masque » peut lire le résultat directement via l’API. Le routeur de LangGraph choisit les outils utiles à chaque message.

```mermaid
flowchart TD
    START([Événement du site React]) --> ROUTE{Action}
    ROUTE -->|Importer ou sélectionner| EXAM[Créer ou retrouver l’examen]
    EXAM --> V8[Classification V8]
    V8 --> V9[Segmentation V9 et filtre V8]
    V9 --> REG[Régression V7b_ft]
    V8 --> OUT[Enregistrer et afficher les sorties disponibles]
    V9 --> OUT
    REG --> OUT
    ROUTE -->|Envoyer un message| CTX[Résoudre le dossier, le fil et l’examen]
    CTX --> PLAN[LangGraph · Query Intelligence]
    PLAN --> EXEC[Exécution des outils autorisés]
    EXEC -->|Question simple| LOCAL[Lecture PostgreSQL et calculs]
    EXEC -->|Question documentaire| DOC[Sous-graphe RAG ou outil MCP]
    EXEC -->|Description consentie| VLM[Ollama vision-langage]
    LOCAL --> SAVE[Assembler et enregistrer la réponse du chat]
    DOC --> SAVE
    VLM --> SAVE
    OUT --> FIN([Site React])
    SAVE --> FIN
```

Le routage du chat produit une liste typée de tâches. Une demande mixte exécute les tâches indépendantes en parallèle, puis assemble leurs blocs de réponse. Le planificateur interroge le modèle de langage avec les derniers messages et une liste fermée d’agents. Son plan est validé par un schéma, et les règles déterministes prennent le relais en cas d’échec. Un vérificateur compare ensuite la réponse documentaire aux passages cités et affiche ses réserves. [Agents](src/backend/agents.py) · [Graphe](src/backend/assistant.py). La réparation automatique d’un plan et les dépendances entre tâches restent des extensions. Le sous-graphe documentaire inclut déjà la relance bornée de recherche ou de rédaction.

## 2. Dès l’arrivée d’une radiographie

1. Le backend contrôle le dossier et valide le DICOM. Il crée un examen ou récupère l’`exam_id` de la radio de test sélectionnée. Une fois le fichier enregistré, l’interface reçoit l’état initial et peut afficher l’aperçu dès qu’il est prêt.
2. Le backend déclenche **les appels Python directs** de classification, segmentation et régression. Cette route effectue seulement la validation, la lecture du cache et les inférences nécessaires. Elle ne passe ni par LangGraph, ni par un Planner, un LLM, le RAG ou MCP.
3. Les trois modèles partagent les pixels décodés du même `exam_id`, puis chacun applique son prétraitement. Les checkpoints sont chargés une fois par processus d’inférence. L’ordre pour un examen est **V8, puis V9, puis V7b_ft**. Publier chaque sortie dès qu’elle est enregistrée. En cas d’échec d’une étape, poursuivre les étapes suivantes quand leurs entrées sont disponibles.
4. Si une sortie est déjà disponible, le backend la renvoie immédiatement. Sinon, il renvoie le statut de l’examen et lance ou réutilise sa tâche d’analyse. Chaque sortie est enregistrée par **examen, version du DICOM, checkpoint, prétraitement et paramètres d’inférence**. La clé tient aussi compte du checkpoint V8 et du seuil de filtrage. Une contrainte d’unicité ou un verrou évite de démarrer plusieurs fois le même calcul.
5. L’interface affiche **chaque carte dès qu’elle est disponible**, sans attendre les deux autres, et associe chaque événement à son `exam_id` et à la version du pipeline. Un flux d’événements peut publier les mises à jour, avec une lecture périodique du statut comme solution simple de démarrage ou de reprise.

| Nœud vision | Outil | Sortie et usage |
|---|---|---|
| Classification | `classify_exam(exam_id)` | Score, seuil effectivement appliqué, règle de ce seuil et classe du modèle. |
| Segmentation | `segment_exam(exam_id)` | État du masque, référence du masque affiché et du masque brut, grille, seuil par pixel, filtre des composantes et filtre du classifieur (score, seuil, appliqué ou non). |
| Mesure et rendu | `render_mask(exam_id, mask_ref)` | Aperçu PNG et fraction de l’image couverte par le masque, calculée en excluant le padding. L’annotation RLE, si disponible, peut être affichée en comparaison. |
| Régression | `estimate_surface(exam_id)` | Estimation indépendante de la fraction de l’image couverte, en pourcentage. |

Les trois modèles s’exécutent même si le classifieur renvoie une classe négative. Le filtre du masque utilise le score déjà calculé. Si V8 échoue, le masque brut reste consultable et le filtre est signalé comme indisponible. Le masque prend l’un de ces états :

| État | Signification |
|---|---|
| `ok` | Le masque est affiché. |
| `mask_empty` | L’U-Net n’a prédit aucune zone au seuil par pixel. |
| `mask_suppressed` | L’U-Net a prédit une zone, masquée parce que le score du classifieur est inférieur au seuil du filtre. Le masque brut reste disponible. |
| `unavailable` | La segmentation a échoué ou dépassé son délai. |

Le seuil du filtre (**0,0555**) est distinct du seuil de décision de la classification (**0,1265**). Un score compris entre les deux donne une classe négative tout en gardant le masque affiché. Un désaccord entre le classifieur et le masque reste donc possible et visible. Les pourcentages de surface concernent la projection radiographique 2D. Ils ne sont pas une mesure du volume pulmonaire ni un indice de gravité.

## 3. Agents, nœuds et outils autorisés

| Composant | Mission | Outils et type de sortie | Prompt proposé |
|---|---|---|---|
| **Query Intelligence** | Identifier les intentions, la radio ou le document mentionné, et les références au fil | Aucun appel direct. Sortie structurée vers le Planner | [query_intelligence.md](prompts/agentic/query_intelligence.md) |
| **Planner** | Transformer une demande composée en tâches et dépendances. Les routes simples sont établies en Python | Propose uniquement des opérations autorisées. Sortie JSON validée | [planner.md](prompts/agentic/planner.md) |
| **Plan Validator / Plan Repairer** | Vérifier les opérations, les droits sur l’examen, le périmètre documentaire et les dépendances. Corriger un plan une seule fois lorsque c’est déterminable | Code et référentiels du backend. Demande une précision si une référence reste ambiguë | |
| **Parcours documentaire** | Choisir entre une recherche ciblée et la lecture d’une page connue | `rag_search`, `read_document_page`. Retourne des extraits et leurs métadonnées | Utilise le plan et les contrats d’outils |
| **Evidence Builder** | Dédupliquer, contrôler le périmètre et préparer le contexte exact de génération | Règles Python. Produit des éléments identifiés par type et provenance | |
| **Evidence Verifier** | Vérifier portée, provenance, unités et valeurs. En option, analyser si une affirmation est soutenue par l’extrait cité | Contrôles Python obligatoires. Vérification textuelle structurée en complément | [evidence_verifier.md](prompts/agentic/evidence_verifier.md) |
| **Evidence Repairer** | Traiter une lacune documentaire avec une recherche ciblée. Garder les éléments déjà disponibles | Déclenche une relance bornée. Reformulation par le LLM en option | [evidence_repairer.md](prompts/agentic/evidence_repairer.md) |
| **Interprète vision** | Expliquer les valeurs renvoyées pour l’examen et, si demandé, les métriques d’évaluation publiées dans le projet | Lit les sorties vérifiées et le registre des modèles. Les calculs sont faits en Python | [vision_interpreter.md](prompts/agentic/vision_interpreter.md) |
| **Answer Agent** | Composer le message final, avec ses citations et les références des aperçus | Reçoit le contexte validé, sans accès direct aux fichiers ni au dossier | [answer_agent.md](prompts/agentic/answer_agent.md) |

Le **Plan Repairer** intervient avant une exécution. L’**Evidence Repairer** intervient après la recherche. Si une génération contient une référence inconnue, on peut redemander une rédaction une fois avec les mêmes extraits. Si elle échoue encore, l’application affiche les extraits vérifiés et indique que la synthèse citée est indisponible. Lors de l’intégration, le budget de relance documentaire doit être partagé avec le sous-graphe actuel pour éviter qu’un essai local soit suivi d’un nouvel essai global.

## 4. Contrat du graphe et mémoire

| Donnée | Contenu |
|---|---|
| `request_context` | Identifiants du dossier, du fil et de l’examen, autorisés côté backend. |
| `event` | `exam_ready` ou `chat_message`, avec identifiant de requête. |
| `plan` | Tâches typées avec `task_id`, `operation`, références résolues et `depends_on`. |
| `task_results` | Une entrée par tâche, avec état `ok`, `unavailable` ou `skipped`, provenance et durée. |
| `evidence` | Extraits documentaires, sorties vision et faits vérifiés du dossier. Des identifiants stables relient chaque élément à son origine. |
| `response` | Texte, références d’images, sources, états partiels et éventuelle question de clarification. |
| `trace` | Nœuds exécutés, versions des prompts, identifiants des éléments de contexte, statuts et durées. |

Le backend conserve les dossiers, examens, conversations, résultats et références de fichiers dans la base applicative. Le DICOM et les aperçus restent dans un stockage de fichiers protégé. Qdrant contient le **corpus BTS**. L’indexation s’effectue en amont du chat, à partir des PDF extraits avec Docling, des chunks et de leurs métadonnées. Chaque lecture de dossier ou d’examen est contrôlée côté serveur, y compris lors d’une relance ou d’une lecture depuis le cache. Le contexte de conversation se limite au fil autorisé. Les journaux techniques utilisent des identifiants opaques et évitent les noms, dates de naissance, pixels et textes de conversation. La trace détaillée par demande est soumise aux mêmes droits d’accès que la conversation. Le site actualise les états par lecture périodique. PostgreSQL conserve les résultats et le worker reprend les examens interrompus au redémarrage. La base applicative reste la source du dossier et des messages.

### Exemple de plan pour un message mixte

Pour « Affiche le masque de cette radio et retrouve les passages de l’annexe A3 sur la fuite d’air persistante », une fois l’examen résolu par le backend, le plan validé ressemble à ceci.

```json
{
  "tasks": [
    {"task_id": "mask", "operation": "segment_exam", "exam_id": "RX-024", "depends_on": []},
    {"task_id": "overlay", "operation": "render_mask", "exam_id": "RX-024", "depends_on": ["mask"]},
    {"task_id": "sources", "operation": "rag_search", "doc_id": "bts_a3_air_leak_2023", "query": "persistent air leak", "depends_on": []}
  ]
}
```

Le Dispatcher peut démarrer `mask` et `sources` ensemble. `overlay` attend le masque. Si la recherche échoue, la réponse peut encore montrer l’image superposée. À l’inverse, une question comme « Quels examens contient ce dossier ? » utilise uniquement l’outil du dossier.

## 5. Ce que les agents connaissent des modèles

L’interprète reçoit **deux types de données**. Les valeurs calculées pour l’examen viennent des outils vision. Les métriques globales viennent du registre d’évaluation et sont liées à une version, une configuration et un split. Le [registre de référence](configs/agentic_model_reference.json) reprend le manifeste et les rapports vérifiés. Il documente également les métriques de classification issues de rapports locaux. Un checkpoint réentraîné sur l’autre machine obtient une nouvelle identité et des métriques mises à jour après évaluation. Tant que cette association n’existe pas, les métriques du nouveau checkpoint restent indisponibles.

| Modèle cible | Paramètres de la démo intégrée dans `main` | Métrique rapportée sur le test interne |
|---|---|---|
| **ResNet18 V8** (classification) | Seuil de dépistage `0.1264865547418594` (90 % de sensibilité en validation) | ROC-AUC **0,916**, rappel **86,6 %**, précision **60,9 %**, spécificité **84,1 %**, F1 **0,715**. Matrice **309 VP, 48 FN, 198 FP, 1 047 VN**. |
| **U-Net V9 filtré par V8** (segmentation) | Grille de sortie **384 × 384**, seuil par pixel **0,30**, minimum **128 pixels** par composante. Masque masqué si le score V8 est inférieur à `0.0555304549634456` (97 % de sensibilité en validation) | Dice moyen sur les 357 radios positives **0,464**. Aucun masque affiché sur **24** radios positives. Un masque a été affiché sur **413 des 1 245 radios négatives**. Sans le filtre : Dice **0,483**, 7 positives sans masque, 842 négatives avec masque. |
| **ResNet18 régression V7b_ft** | Surface exprimée en pourcentage de l’image | MAE **0,241 point de pourcentage** sur l’ensemble, **0,778 point** sur les positives. MAE équilibrée **0,432 point**. Biais moyen sur les positives **−0,447 point**. |

Ces modèles ont été entraînés sur un train augmenté. Leurs seuils et le filtre ont été fixés sur la validation, puis évalués une seule fois sur le test interne. Par rapport aux modèles précédents (V3B, U-Net V4 et régression V2), les gains sont : ROC-AUC **+0,015** [IC 95 % +0,001 ; +0,029], Dice **+0,104** [+0,081 ; +0,127] avec **47 % de fausses alertes en moins** (413 contre 773), erreur de surface équilibrée **−0,036 point** [−0,062 ; −0,012]. Les modèles précédents et leurs métriques restent dans le registre, sous `previous_models`. [Rapport V7/V8/V9](docs/vision_v7_rapport.md)

Les chiffres du classifieur ci-dessus correspondent au seuil de dépistage de la démo. Au seuil **0,30** (meilleur F1 en validation), V8 donne sur le test un rappel de **73,1 %** et une spécificité de **91,6 %**. Le seuil du filtre (**0,0555**) ne sert qu’à masquer le masque : il ne doit jamais être présenté comme un seuil de décision. L’agent doit préciser le modèle, le seuil et le split avant de comparer deux mesures. Le score d’une radio est présenté comme **un score du modèle**. La MAE est une moyenne de test et ne donne pas une marge d’erreur pour la radio affichée. Les modèles n’ont été évalués que sur le corpus SIIM-ACR, sans validation externe. [Manifeste](vision/demo_release.json) · [Registre](configs/agentic_model_reference.json)

**Exemples fictifs.**
- Pour un score de **0,84**, une surface du masque de **3,2 %** et une estimation de **2,8 %**, la réponse peut dire : « Le score de classification dépasse le seuil du modèle (0,1265). Le masque couvre 3,2 % de la radiographie. Le régresseur estime cette surface à 2,8 %, soit 0,4 point de moins. »
- Pour un score de **0,03** et l’état `mask_suppressed` : « Le score de classification est sous le seuil du modèle. L’U-Net avait proposé une zone, qui n’est pas affichée car le score est aussi sous le seuil du filtre (0,0555). Le masque brut peut être consulté. » La réponse ne dit pas qu’il n’y a pas de pneumothorax.
- Pour un score de **0,10** et l’état `ok` : « Le score est sous le seuil de décision (0,1265), donc la classe est négative, mais il dépasse le seuil du filtre (0,0555) : la zone proposée par l’U-Net reste affichée. Les deux sorties sont en désaccord. »

Le calcul des écarts est fourni à l’agent par le backend. Les sorties restent des prédictions du prototype.

## 6. Provenance de la réponse et trace des passages

1. **Récupération** · Le RAG renvoie une liste classée d’extraits après recherche et sélection. Une tentative journalise la requête, le périmètre et les passages retournés.
2. **Contexte de génération** · L’Evidence Builder sélectionne les passages utiles. Chaque tentative garde le texte exact transmis et son alias `S1`, `S2`, etc.
3. **Citations finales** · La réponse ne peut référencer que les alias disponibles pour cette génération. Chaque citation se résout vers le PDF, la page et le passage.
4. **Support de l’affirmation** · Le contrôle des alias existe dans le graphe actuel. Le vérificateur sémantique évalue si le passage justifie effectivement la phrase, et un contrôle Python signale les nombres absents des passages. Ses verdicts doivent être évalués sur des exemples annotés avant d’être utilisés comme garantie de qualité.

Le graphe actuel expose ces étapes sous `retrieval_attempts`, `selected_passages`, `generation_attempts[].context` et `cited_passages`. Dans le graphe principal, les sorties vision sont assemblées sous des champs structurés séparés des citations BTS. La réponse peut rendre ensemble les deux types de résultats sans présenter un extrait BTS comme preuve d’une prédiction sur une radio.

## 7. MCP dans le déploiement

Le premier serveur MCP est **documentaire**. Il expose `rag_search` et, après intégration, `read_document_page`. Il appelle la bibliothèque RAG existante ou son adaptateur HTTP interne. L’outil de recherche renvoie les passages **avant génération**. Cela évite de faire répondre un agent à l’intérieur de l’outil puis de synthétiser cette réponse une deuxième fois. Le client MCP s’exécute côté backend, au niveau du nœud documentaire.

| Outil prévu | Entrées | Sorties |
|---|---|---|
| `rag_search` | `query`, `mode`, `doc_id` facultatif, `candidate_k`, `top_k` | Passages structurés avec `id`, `doc_id`, `title`, `page`, `text`, `source_url`, et durées |
| `read_document_page` | `doc_id` et `page` entière à partir de 1 | Page extraite, titre, texte et référence au document |

Le serveur valide les tailles, les modes et les identifiants contre le catalogue. Le filtre documentaire doit arriver jusqu’aux deux branches Qdrant. La phase locale utilise **stdio**. Un service partagé utiliserait **Streamable HTTP** sur `/mcp` avec contrôles d’accès, validation d’Origin, autorisations et timeouts. Les profils sont des exemples. Le serveur stdio et le client sont intégrés. Activer le parcours MCP avec `PULMOGUARD_MCP=true`. Le transport HTTP partagé reste une extension. [Configuration et contrats MCP](configs/mcp/README.md) · [Transports MCP](https://modelcontextprotocol.io/specification/2025-11-25/basic/transports) · [SDK Python MCP](https://github.com/modelcontextprotocol/python-sdk)

## 8. Cas d’usage et comportement attendu

| Cas | Chemin d’exécution | Résultat attendu |
|---|---|---|
| Importer une nouvelle radio | Validation et inférences vision directes | Aperçu, état « analyse en cours », puis trois cartes indépendantes. |
| Sélectionner une radio déjà analysée | Lecture des sorties versionnées | Résultats réaffichés sans inférence supplémentaire. |
| Sélectionner une radio partiellement analysée | Lecture des sorties présentes et calcul des sorties manquantes | Les résultats présents s’affichent immédiatement. |
| Double clic, deuxième onglet ou reconnexion | Réutiliser l’analyse de même clé | Un seul calcul par sortie et récupération du statut existant. |
| Changer d’examen avant la fin | Suivre le nouvel `exam_id` dans l’interface | Les résultats reçus pour l’ancien examen restent rattachés à celui-ci. |
| Fichier illisible, invalide ou format non pris en charge | Validation du fichier | Erreur d’import explicite, aucune inférence lancée. |
| Une inférence échoue ou dépasse son délai | Enregistrer son état séparément | Les cartes disponibles restent visibles. Une relance ciblée porte sur la sortie manquante. |
| Masque vide ou modèles en désaccord | Rendre les sorties telles qu’elles ont été calculées | Un masque vide au seuil se distingue d’un échec. Le score, le masque et l’estimation restent lisibles séparément. |
| Zone masquée par le filtre du classifieur | Appliquer le filtre au masque calculé, conserver le masque brut | La carte indique `mask_suppressed`, le score et le seuil du filtre. Le masque brut reste consultable. L’état se distingue d’un masque vide. |
| Nouveau checkpoint ou nouvelle configuration | Consulter la clé d’inférence à jour | Recalcul de la sortie concernée. Les anciennes valeurs restent associées à leur version. |
| Cliquer sur « Voir le masque » ou « Comparer les surfaces » | Lecture API et calcul de l’écart dans le code | Affichage ou comparaison immédiate si les deux sorties sont disponibles. |
| Demander « Montre le masque de cette radio » dans le chat | Route simple vers l’examen actif et sa sortie | Réponse structurée. Si l’analyse est en cours, afficher son état. |
| Demander « Affiche les examens du dossier » | Lecture du dossier autorisé | Liste des examens. |
| Demander « Que signifie ce score ? » | Lecture du résultat et de son seuil, explication à la demande | Valeurs exactes et explication du score. La carte reste affichée pendant la rédaction éventuelle. |
| Poser une question générale sur le guide BTS | Sous-graphe RAG | Extraits cités avec pages. Aucun examen nécessaire. |
| Demander une page précise du PDF | Lecture directe de la page | Page et source disponibles sans recherche hybride. |
| Demander masque et documentation dans le même message | Deux tâches indépendantes | Le masque s’affiche sans attendre la recherche documentaire. |
| Chercher un passage à partir d’un résultat vision | Dépendance explicite dans le plan du chat | La recherche attend la donnée utile. Les cartes vision suivent leur propre circuit. |
| Écrire « compare mes deux dernières radios » | Résoudre les deux examens dans le dossier, puis lire les sorties comparables | Présenter séparément les dates et les valeurs. Signaler les versions différentes ou les résultats manquants. |
| Demander « cette radio » alors que plusieurs examens conviennent | Demande de clarification ciblée | Aucun examen choisi arbitrairement. |
| Demander un examen d’un autre dossier ou perdre l’accès pendant un traitement | Contrôler les droits côté serveur à chaque accès | L’image, la trace et les résultats ne sont pas accessibles hors du dossier autorisé. |
| Source absente, RAG lent ou MCP indisponible | Délai et relance documentaire bornés | Afficher les résultats vision disponibles et indiquer que la réponse documentaire est indisponible. |

### Comment mesurer la latence

- **Visibilité.** Mesurer le temps jusqu’à l’aperçu, le temps jusqu’au premier résultat et le temps jusqu’aux trois résultats. Pour le chat, mesurer séparément une action sur des sorties déjà calculées et une question documentaire.
- **Diagnostic.** Ventiler transfert, décodage DICOM, file d’attente, prétraitement, inférence par modèle, rendu et enregistrement. Mesurer sur la machine de déploiement avec modèle froid, modèle chargé, cache résultat et plusieurs examens simultanés.
- **Acceptation.** Vérifier avec la trace technique qu’un import valide déclenche bien les trois modèles sur le même examen, avec zéro appel Planner, LLM, RAG ou MCP. Vérifier que chaque sortie déjà prête s’affiche avant la fin de l’analyse. Comparer la médiane et le 95e percentile des configurations testées avant de fixer un objectif chiffré.

## 9. Routage concret du chat

| Demande | Étapes | Appel Ollama |
|---|---|---|
| « Quelles radios contient ce dossier ? » | Lire PostgreSQL et renvoyer la liste | Aucun |
| « Montre le masque » | Résoudre l’examen actif, lire et afficher son masque | Aucun |
| « Compare les surfaces » | Lire les deux mesures du même examen, calculer l’écart en points de pourcentage côté backend | Aucun pour afficher les valeurs et l’écart |
| « Explique ce score » | Lire le score et son seuil. Utiliser l’interprète vision seulement si une explication libre est demandée | Génération facultative |
| « Montre la page 2 de l’annexe A3 » | Résoudre le document et lire la page extraite | Aucun en consultation directe |
| « Que dit le BTS sur ce résultat ? » | Résoudre l’examen, déduire le sujet à partir des sorties disponibles, récupérer des passages BTS, puis produire une synthèse citée | Embedding pour la recherche hybride, génération pour la synthèse |
| « Montre le masque et cherche dans l’annexe A3 » | Lire le résultat et rechercher les passages indépendamment, puis présenter les deux résultats | Uniquement pour la partie documentaire si nécessaire |
| « Décris ce que tu vois sur l’image » | Appeler `describe_exam_image` si le mode multimodal est activé et que l’envoi de l’aperçu est autorisé dans le chat | Appel vision-langage à la demande |

Pour une question BTS contextualisée, le RAG reçoit **le sujet de recherche et les filtres documentaires**, par exemple « pneumothorax, évaluation initiale, BTS 2023 ». Il récupère le texte des PDF. Les conclusions documentaires sont présentées avec leurs citations, dans un bloc distinct de la prédiction vision. Si la question dépend d’un contexte que l’image et les résultats ne fournissent pas, demander la précision ou répondre au niveau général du guide.

### Mode multimodal sur demande

L’outil activable avec `PULMOGUARD_MULTIMODAL=true` dispose de deux modes. `original` transmet seulement l’aperçu de la radio et la question. `overlay` transmet l’original et la superposition identifiés séparément, avec les seules mesures utiles déjà calculées côté backend. Le prompt demande une description observable, des repères à l’écran et une indication d’incertitude lorsque la zone n’est pas visible. La description est séparée des résultats calculés par les trois modèles. Le transfert d’un aperçu vers le desktop exige que le mode soit activé et demandé pour cet examen. Utiliser des images non identifiantes pour la démo.

## 10. Ollama distant et latence

Le backend appelle l’API Ollama du desktop via Tailscale. Le navigateur communique avec FastAPI sur le Mac. La configuration actuelle `OLLAMA_URL` est utilisée pour la génération et les embeddings BGE-M3. Le modèle d’embedding doit rester compatible avec les vecteurs déjà indexés. Les accès et réglages du serveur restent côté backend. [Connexion et configuration](README_IMPLEMENTATION.md#connexion-à-ollama-via-tailscale) · [API Ollama](https://docs.ollama.com/api/chat)

| Mesure sur le desktop | Premier texte | Réponse complète |
|---|---:|---:|
| Prompt court en streaming, modèle à charger | 3,94 s | 5,20 s |
| Même prompt, modèle déjà chargé | 0,07 s | 1,32 s |

Ces chiffres concernent Qwen 3.5 9B sur un exemple fictif, hors RAG. Un premier essai distinct avait pris 32,6 s. Pour la démo, prévoir le préchargement et `keep_alive: "10m"`, limiter le contexte aux passages utiles et éviter les appels LLM pour la lecture de résultats. Avant l’intégration, mesurer une requête RAG complète avec BGE-M3 et Qwen pour vérifier l’effet des chargements successifs. Le chemin documentaire validé peut afficher l’état de la recherche ou les sources disponibles pendant la rédaction. Le statut final « réponse vérifiée » arrive après le contrôle des citations. [Durée de maintien en mémoire Ollama](https://docs.ollama.com/faq#how-do-i-keep-a-model-loaded-in-memory-or-unload-it-immediately)

## 11. Mise en place et vérification

| Étape | À réaliser et à valider |
|---|---|
| **1. Documentaire** | Garder `/graph/ask` comme référence. Tester recherche globale, annexe imposée, page directe, référence ambiguë, résultats vides et citations inconnues. Comparer les traces et vérifier manuellement les citations sur un jeu de questions. |
| **2. Circuit vision direct** | Ajouter les routes d’import et de sélection. Brancher les trois inférences, leurs versions et le cache. Tester la publication progressive, les accès par dossier et l’absence d’appel agentique sur ce circuit. Mesurer la latence sur la machine cible. |
| **3. Graphe principal** | Implémenter les schémas d’événements, le Planner typé et la validation. Tester les routes avec des outils simulés, dont une tâche dépendante, des échecs partiels et un plan qui reste invalide après réparation. |
| **4. Réponse et prompts** | Charger les templates versionnés, valider leurs sorties et tester un score au seuil, un masque vide, un désaccord entre modèles et une demande de métrique absente. Tester que des consignes présentes dans un PDF restent traitées comme du contenu. |
| **5. MCP** | Implémenter les deux outils, tester `tools/list` et `tools/call`, puis comparer les extraits au chemin Python direct. Simuler une panne du serveur et vérifier que la branche vision reste utilisable. |
| **6. Démo complète** | Importer un DICOM non identifiant, voir les trois sorties, reprendre le fil et poser une question mixte. Inspecter l’`exam_id`, les versions des modèles, les passages envoyés et les pages citées. |

[Documentation LangGraph · StateGraph, nœuds et branchements](https://docs.langchain.com/oss/python/langgraph/graph-api)
