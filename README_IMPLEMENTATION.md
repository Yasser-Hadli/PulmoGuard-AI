# PulmoGuard AI · Plan de mise en œuvre de l’application locale

PulmoGuard est une application de recherche qui tourne sur l’ordinateur de l’utilisateur. À la création d’un dossier patient, elle ouvre automatiquement une première discussion. Depuis cette discussion, l’utilisateur peut déposer plusieurs radiographies DICOM, consulter les résultats associés à chaque examen et interroger le corpus BTS. La première démonstration utilise des dossiers fictifs.

Ce document fixe l’ordre de réalisation et les tests d’acceptation. Le site, l’API des dossiers et examens, le circuit vision et le chat sont implémentés. Le tableau des tables distingue le schéma actuel des extensions prévues. Le [README agentique](README_AGENTIC.md) détaille les agents, les outils, les prompts et le graphe documentaire.

## Format de l’application

PulmoGuard sera **une application web locale**, avec une interface **React + TypeScript (Vite)** et un backend **FastAPI**. L’utilisateur ouvre le site dans son navigateur sur le Mac. En développement, Vite transmet les requêtes API à FastAPI. Pour la démo installée, le Mac sert le site compilé et l’API depuis une même origine locale. Le desktop distant sert aux appels Ollama.

L’interface du produit sera développée en React. Les scripts de démonstration vision existants servent à vérifier les modèles et leurs réglages. Le plan de livraison cible le navigateur sur macOS, avec la possibilité d’accéder à la même interface depuis un autre navigateur si le déploiement évolue.

## Architecture retenue

```mermaid
flowchart LR
    UI["Interface locale<br/>Dossiers, chat et examen actif"] --> API["API FastAPI"]
    API --> DB["PostgreSQL<br/>Dossiers, examens, messages et résultats"]
    API --> FS["Fichiers locaux<br/>DICOM, aperçus et masques"]
    API -->|Radio importée ou sélectionnée| V["Service vision<br/>V8, V9 et V7b_ft"]
    V -->|Une sortie par modèle| API
    API -->|Question nécessitant une orchestration| G["LangGraph"]
    G -->|Question documentaire| R["RAG BTS et Qdrant sur le Mac"]
    G -->|Génération via Tailscale| O["Ollama sur le desktop"]
    R -->|Embeddings et génération via Tailscale| O
```

| Élément | Décision |
|---|---|
| Déploiement initial | Site web et backend sur le Mac, accessibles via `localhost`. PostgreSQL tourne dans Docker Compose avec un volume persistant. |
| Inférence de langage | Le desktop héberge uniquement Ollama. Le backend PulmoGuard s’y connecte via Tailscale pour les appels des agents et du RAG. |
| Base applicative | PostgreSQL pour les dossiers, les conversations, les références de fichiers, les exécutions et les résultats. |
| Fichiers | DICOM et images dérivées dans un répertoire local dédié. Le backend sert les aperçus via l’identifiant de l’examen. |
| Modèles de référence | Classifieur V8, segmenter V9 avec filtre V8, régresseur V7b_ft. Vérifier la disponibilité des checkpoints avant l’intégration. |
| Documentation | Qdrant pour les extraits du corpus BTS. Les données des dossiers restent du côté applicatif. |
| Progression | Lecture périodique du statut de l’examen pour la première version. Les cartes s’affichent séparément. |
| MCP | Adaptateur documentaire à intégrer après validation du RAG et du chat. L’import DICOM passe directement par le service vision. |

### Connexion à Ollama via Tailscale

Backend, PostgreSQL, Qdrant, service vision et fichiers restent sur le Mac. Le backend envoie au desktop seulement les entrées nécessaires à l’appel Ollama. Dans le code actuel du RAG, `OLLAMA_URL` sert à la génération et aux embeddings. Avec une seule URL, le desktop doit fournir aussi **BGE-M3** pour les recherches denses et hybrides. Conserver le même modèle d’embeddings que celui qui a produit l’index Qdrant existant. Si on veut déléguer exclusivement la génération au desktop, ajouter une configuration distincte pour les embeddings.

Sur le desktop, conserver Ollama sur la boucle locale et publier son API via **Tailscale Serve** avec un accès limité aux clients autorisés. L’API locale d’Ollama fonctionne sans authentification propre. Reporter l’URL HTTPS affichée par Serve dans la configuration locale de PulmoGuard.

```dotenv
OLLAMA_URL=https://nom-du-desktop.nom-du-tailnet.ts.net
```

Depuis le même environnement que FastAPI, vérifier d’abord `GET /api/tags`, puis un appel de génération et un appel d’embedding. Si le backend tourne dans Docker, faire ces vérifications depuis son conteneur. Un échec réseau doit être signalé dans le chat, tandis que l’analyse vision locale et la lecture des sorties enregistrées continuent. Le futur outil multimodal n’envoie un aperçu de radio au desktop que si ce mode est activé et demandé.

[Configuration RAG](src/rag/config.py) · [Ollama Connectivité et authentification](https://docs.ollama.com/api/authentication) · [Tailscale Serve](https://tailscale.com/docs/features/tailscale-serve)

## Étape 0 — Récupérer et vérifier les briques existantes

1. Vérifier la branche de travail et récupérer les commits qui contiennent les checkpoints et la démo V8/V9/V7b_ft. Les PR [#3](https://github.com/Yasser-Hadli/PulmoGuard-AI/pull/3) et [#4](https://github.com/Yasser-Hadli/PulmoGuard-AI/pull/4) ont été fusionnées dans `main`. Vérifier leur présence dans la branche d’intégration choisie avant de changer de manifeste.
2. Récupérer les poids via Git LFS et vérifier que les trois fichiers sont de vrais checkpoints chargés par la démo. Utiliser le [manifeste de démo](vision/demo_release.json) de la branche intégrée et le [rapport des modèles retenus](docs/vision_v7_best_models.json).
3. Récupérer la branche du service vision d’Anas si elle est disponible. Relire son API et son cache avant de la brancher. Le chemin de secours est de réutiliser les fonctions d’inférence de [vision_demo.py](src/vision/pipelines/vision_demo.py).
4. Vérifier le parcours documentaire existant sur `POST /graph/ask` avec une question sur l’annexe A3.

**Validation.** La démo charge les trois checkpoints ciblés, une radio de test produit les trois sorties et le RAG renvoie des passages avec leur provenance.

## Étape 1 — Installer PostgreSQL et créer les tables

Ajouter un service PostgreSQL au [Docker Compose](docker-compose.yml), avec un volume persistant, une vérification de disponibilité et une configuration d’accès locale. Le backend applique les migrations au démarrage. SQLAlchemy gère l’accès aux données et Alembic versionne le schéma.

| Table proposée | Données et liens |
|---|---|
| `patient_folders` | Identifiant opaque, nom, prénom, date de naissance et dates de création/mise à jour. |
| `conversations` | Identifiant et `folder_id`. Une première conversation est créée avec le dossier. |
| `messages` | `conversation_id`, rôle, contenu, date et éventuelles références d’examen ou de sources. |
| `exams` | `folder_id`, empreinte DICOM, version du pipeline, état et sorties structurées. Les fichiers sont rattachés par identifiant. L’unicité par dossier et empreinte évite les calculs répétés. |
| Historique de plusieurs versions | La première version conserve les sorties du pipeline courant par examen. Des tables distinctes d’exécutions et de sorties peuvent être ajoutées si des comparaisons historiques sont nécessaires. |

**Validation.** Partir d’une base vide, appliquer les migrations, créer un dossier fictif et vérifier qu’il reste présent après redémarrage. Les journaux techniques utilisent des IDs plutôt que les noms et dates de naissance.

## Étape 2 — Créer le dossier et ouvrir automatiquement le chat

1. Ajouter `POST /folders`. Le backend crée le dossier et la première discussion dans **une seule transaction**, puis renvoie `folder_id` et `conversation_id`.
2. Ajouter `GET /folders`, `GET /folders/{folder_id}/conversations`, puis la lecture et l’ajout de messages sous `/folders/{folder_id}/conversations/{conversation_id}/messages`.
3. Après la création, l’interface ouvre directement le fil retourné. À l’ouverture d’un dossier existant, elle recharge ses conversations. Le backend vérifie le rattachement de la conversation au dossier à chaque lecture et écriture. L’autorisation du compte sur le dossier est contrôlée côté serveur.

**Validation.** Créer deux dossiers fictifs dans Swagger ou avec `curl`, écrire dans le dossier A et retrouver le message après redémarrage. Lire l’identifiant du fil de A depuis le dossier B doit échouer.

## Étape 3 — Importer le DICOM et lancer les trois modèles

1. Ajouter `POST /folders/{folder_id}/exams` pour l’import DICOM et une action de sélection d’une radio du jeu de test. Valider le format, la taille et le décodage avant de démarrer l’analyse.
2. Enregistrer le fichier sous un identifiant interne, créer l’examen côté serveur et retourner son identifiant avec l’état de l’analyse. L’interface affiche l’examen et son état dans le fil actif.
3. Déclencher directement **V8 → V9 → V7b_ft**, successivement, à partir des pixels de la même radio. Ce chemin ne déclenche aucun appel LLM, Planner, RAG ou MCP. Le filtrage du masque réutilise le score de V8 déjà calculé. Si une étape échoue, enregistrer son état et poursuivre les étapes suivantes possibles. Si le classifieur échoue, le masque brut reste consultable avec un état explicite du filtre.
4. Pour la démo, conserver les réglages du manifeste intégré. Le seuil V8 **0,1265** concerne la classe affichée. Le seuil V8 **0,0555** concerne le filtre du masque. Le masque peut rester affiché même si la classe prédite est négative.
5. Exposer `GET /folders/{folder_id}/exams/{exam_id}` pour le statut et les sorties. Publier la classification et la régression lorsqu’elles sont disponibles. Pour la segmentation, distinguer le masque brut, le masque affiché, un masque vide, un masque retiré par le filtre et un échec de calcul.
6. Réutiliser chaque sortie si l’empreinte du DICOM, le checkpoint, le prétraitement et les paramètres correspondent. Pour une sortie filtrée, la clé inclut aussi la version V8 et le seuil du filtre. Relancer uniquement les résultats manquants ou en échec.

**Validation.** Importer une radio et obtenir trois résultats liés au même `exam_id`. Tester un double clic, un DICOM invalide, un changement d’examen en cours de calcul et l’échec d’un seul modèle. Rouvrir l’examen et vérifier la réutilisation des résultats. Mesurer sur la machine cible le délai jusqu’à l’aperçu, jusqu’à la première carte et jusqu’aux trois sorties, à froid et avec cache.

## Étape 4 — Relier les résultats et le RAG au chat

| Action dans le chat | Exécution attendue |
|---|---|
| « Affiche le masque. » | Lire le masque de l’examen actif. Si plusieurs examens correspondent, demander lequel afficher. |
| « Compare les deux surfaces. » | Lire les deux valeurs, calculer l’écart en points de pourcentage côté backend et afficher leurs origines. |
| « Que signifie ce score ? » | Donner le score, le seuil et la classe du modèle utilisés pour cet examen. L’interprète vision explique les valeurs vérifiées à la demande. |
| « Que dit l’annexe A3 sur la fuite d’air persistante ? » | Appeler le parcours documentaire, filtrer sur le bon PDF et renvoyer les passages cités. |
| « Montre le masque et retrouve les passages BTS. » | Lire le résultat vision et lancer le RAG. Le masque peut s’afficher pendant la recherche. |

Le graphe principal orchestre les demandes composées. Les agents reçoivent les résultats nécessaires et des identifiants opaques. L’interface récupère les images et les valeurs structurées depuis l’API. Les surfaces sont affichées en pourcentage de l’image 2D. La réponse documentaire conserve le PDF, la page et l’extrait de chaque citation.

**Validation.** Tester une demande vision, une demande documentaire et une demande mixte. Vérifier le bon examen, les citations et les passages transmis à la génération. Simuler un RAG indisponible et confirmer que le résultat vision reste visible.

## Étape 5 — Mettre en place le site React

- **À gauche** · liste des dossiers, recherche et formulaire « Nouveau patient ».
- **Au centre** · conversation ouverte automatiquement, ajout d’un DICOM, messages et cartes de résultats. Un import valide déclenche l’analyse sans message supplémentaire.
- **À droite** · examen actif, accès aux radios précédentes, aperçu, choix entre masque brut et masque filtré, score et surfaces. Une citation permet d’ouvrir son document.

Le site appelle uniquement le backend FastAPI. Prévoir des composants séparés pour la liste des dossiers, le fil, la carte de résultats, la visionneuse et les citations. Stocker la référence de l’examen actif avec le fil ou la session. Lors d’un changement d’examen, rattacher chaque réponse asynchrone à l’ID qui l’a déclenchée.

**Validation.** Créer un dossier, importer deux radios, changer d’examen, poser une question et fermer l’interface. Après réouverture, retrouver le fil et les résultats du bon examen.

## Étape 6 — Ajouter MCP côté documentaire

Implémenter `rag_search` et `read_document_page` selon le [contrat MCP](configs/mcp/README.md). Le backend devient client du serveur MCP. Les sorties restent structurées, avec texte, document, page et source. Conserver le filtre documentaire sur les relances et éviter que le serveur MCP rappelle le graphe qui l’utilise.

**Validation.** Comparer les passages retournés par le chemin direct et par MCP pour une même requête filtrée. Simuler une panne MCP et vérifier que l’import et les résultats vision continuent de fonctionner.

## Démo finale à préparer

1. Ouvrir l’application locale et créer un dossier fictif. La discussion s’ouvre automatiquement.
2. Déposer une radio DICOM. L’aperçu et les trois sorties arrivent séparément.
3. Consulter le masque brut et le masque filtré. Comparer la surface du masque à celle du régresseur.
4. Poser une question sur l’annexe A3 et ouvrir la page citée.
5. Rouvrir le même dossier après redémarrage pour retrouver le fil et les résultats.

**Premier lot** · PostgreSQL, migration initiale, création du dossier et de sa discussion, enregistrement et lecture des messages. Les commandes de test sont ci-dessous.


## Lancer l’application locale

Le site React est servi par FastAPI à [http://127.0.0.1:8020](http://127.0.0.1:8020). PostgreSQL démarre dans le profil Compose `app` et les migrations s’appliquent au lancement. Placer les trois checkpoints Git LFS V8, V9 et V7b_ft aux chemins du manifeste vision. Le corpus BTS et l’index Qdrant existants sont réutilisés.

```bash
docker compose up --build --wait backend
curl --fail http://127.0.0.1:8020/health
```

Créer le compte administrateur une fois avec `docker compose exec backend python -m src.backend.auth`. Dans l’application, l’admin crée les comptes médecins et peut parcourir leurs dossiers en lecture seule. Un médecin s’authentifie pour travailler sur ses propres dossiers. Le compte admin peut également attribuer les dossiers existants depuis **Dossiers à attribuer**. Il peut transférer un dossier, réinitialiser un mot de passe et désactiver un compte, ce qui ferme les sessions de ce médecin. Chaque consultation et chaque action de l’administrateur est écrite dans le journal, à raison d’une ligne par action, dossier et minute.

La migration `0005` ajoute les comptes rendus, l’état des comptes et les actions du journal. Elle s’applique au démarrage du backend.

Ouvrir [Swagger](http://127.0.0.1:8020/docs), se connecter avec `POST /auth/login` et un compte médecin, puis exécuter `POST /folders` avec un dossier fictif.

```json
{
  "first_name": "Nora",
  "last_name": "Exemple",
  "date_of_birth": "1990-03-14"
}
```

La réponse renvoie `folder_id` et `conversation_id`. Utiliser les deux valeurs dans
`POST /folders/{folder_id}/conversations/{conversation_id}/messages` avec
`{"content":"Bonjour PulmoGuard"}`. La même route en GET relit le fil.
`GET /folders` liste les dossiers et `GET /folders/{folder_id}/conversations` liste leurs fils.
Les dossiers acceptent `limit` et `offset`. Le fil accepte `limit` et `after_id` pour lire les messages suivants, et `before_id` pour remonter dans l’historique.

Pour vérifier la persistance, arrêter puis relancer les services sans supprimer le volume.

```bash
docker compose stop backend postgres
docker compose up --wait backend
```

La route de messages enregistre le texte. La route de chat orchestre les réponses et conserve leurs références aux examens ou aux sources. L’interface React permet de créer un dossier, d’importer un DICOM, de consulter la progression et d’interroger le corpus. Le service écoute sur la boucle locale et cette première édition sert à la démonstration avec des dossiers fictifs. Les identifiants vérifient le rattachement d’une conversation à son dossier. Les comptes protègent les dossiers, mais l’application écoute en HTTP sur la boucle locale. HTTPS et une revue de sécurité restent nécessaires avant un accès partagé.

Pour lancer les tests du backend dans un environnement léger avec `uv` :

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/backend tests/rag tests/vision -q
```


`PULMOGUARD_DEMO_DATASET` peut pointer vers le dossier DICOM SIIM–ACR pour afficher les exemples intégrés. Pour vérifier le flux complet depuis le terminal :

```bash
python3 scripts/smoke_pulmoguard.py --username identifiant-medecin
```

`PULMOGUARD_MULTIMODAL=true` active la description vision-langage. Le site demande l’autorisation de transférer l’aperçu pour chaque demande de description. Avec `PULMOGUARD_MCP=true`, le backend réutilise une session MCP stdio pour les recherches documentaires et la réouvre si le transport est interrompu.

`PULMOGUARD_ANSWER_MODEL` choisit le modèle de rédaction sur le serveur défini par `PULMOGUARD_OLLAMA_URL`. Le profil `qwen3:4b-instruct-2507-q4_K_M` peut être activé une fois ce modèle installé sur ce serveur. Le chat demande un contexte de 3 072 jetons et un maintien du modèle en mémoire de 30 minutes.

L’option `--dicom /chemin/vers/exemple.dcm` teste l’import plutôt que le bouton d’exemple. Le script crée des dossiers fictifs et vérifie les trois sorties, les PNG, le refus d’accès par l’autre dossier et une réponse BTS citée. Dans le navigateur, le site affiche l’état des examens par lecture périodique. La rédaction sourcée est rendue après vérification des références.

[Résultats de la vérification de bout en bout](docs/application_validation.md)
