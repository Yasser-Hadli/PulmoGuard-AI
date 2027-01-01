# PulmoGuard AI

PulmoGuard AI est un prototype académique qui réunit l’analyse de radiographies thoraciques et la consultation des recommandations de la British Thoracic Society (BTS). L’application web locale permet de joindre un DICOM à une discussion, de consulter les sorties des modèles vision et de poser des questions sur le corpus BTS 2023 avec des citations consultables.

| Fonction | Résultat |
|---|---|
| Classification | Un score V8 et une classe prédite **Positif** ou **Négatif** pour la radiographie |
| Segmentation | Un masque U-Net V9 superposé à la radiographie après application du filtre V8 |
| Régression | Une estimation indépendante de la surface en pourcentage de la radiographie |
| Assistant documentaire | Une réponse en français fondée sur les extraits retrouvés, avec accès au passage et à la page du PDF |

[Installation](#installation-et-d%C3%A9marrage) · [Architecture](#architecture) · [Données](#donn%C3%A9es-vision) · [Expériences](#les-trois-phases-exp%C3%A9rimentales) · [Résultats](#r%C3%A9sultats-sur-le-test-interne) · [Reproduction](#reproduire-les-exp%C3%A9riences) · [Tests](#v%C3%A9rifications)

## Installation et démarrage

### Prérequis

- Git et Git LFS pour récupérer les checkpoints.
- Docker avec Docker Compose pour lancer l’application et ses services.
- Un serveur Ollama joignable depuis les conteneurs pour les questions documentaires. Installer les modèles sur le serveur qui exécute Ollama.
- Un fichier DICOM monochrome pour tester l’import. Le corpus SIIM–ACR est requis pour les exemples intégrés et pour reproduire les expériences vision.

### 1. Préparer le dépôt

```bash
git clone https://github.com/Yasser-Hadli/PulmoGuard-AI.git
cd PulmoGuard-AI
git lfs install
git lfs pull
test -f .env || cp .env.example .env
```

Si le dépôt est déjà présent, effectuer ces opérations depuis sa racine. Les trois checkpoints attendus et leurs seuils figurent dans [vision/demo_release.json](vision/demo_release.json).

### 2. Configurer Ollama et le corpus

Sur la machine qui héberge Ollama, installer les modèles du profil documentaire présenté ici.

```bash
ollama pull bge-m3
ollama pull qwen3:4b-instruct-2507-q4_K_M
```

Dans `.env`, renseigner ces valeurs en adaptant les URL à l’installation.

```dotenv
PULMOGUARD_OLLAMA_URL=http://host.docker.internal:11434
PULMOGUARD_ANSWER_MODEL=qwen3:4b-instruct-2507-q4_K_M
PULMOGUARD_MCP=true
OLLAMA_URL=http://host.docker.internal:11434
EMBEDDING_MODEL=bge-m3
```

`PULMOGUARD_OLLAMA_URL` est utilisée par le chat web pour les embeddings, le planificateur, la rédaction et le vérificateur. Elle doit viser la machine où Ollama tourne réellement : si elle ne répond pas, le chat affiche un bandeau qui nomme le problème et restitue les passages sans synthèse. `PULMOGUARD_ANSWER_MODEL` doit figurer dans `ollama list` sur cette machine. `PULMOGUARD_AGENTS=rules` désactive les agents qui utilisent un modèle de langage. `OLLAMA_URL` et `EMBEDDING_MODEL` sont utilisées par le service RAG autonome, notamment pour indexer le corpus. Si Ollama tourne sur une autre machine par Tailscale, mettre l’adresse privée du serveur dans les deux URL. Le modèle d’embeddings doit rester cohérent entre l’indexation et la recherche.

Sur une installation Qdrant vide, construire l’index à partir des passages fournis dans le dépôt.

```bash
docker compose up -d --build rag-api
docker compose exec rag-api python -m src.rag.cli stats
docker compose exec rag-api python -m src.rag.cli ingest
```

`ingest` recrée la collection configurée. L’exécuter pour un nouvel index ou un réindexage planifié. Les commandes d’extraction et d’évaluation du corpus sont détaillées dans le [README du RAG](README_RAG.md).

### 3. Lancer l’application

```bash
docker compose up -d --build --wait backend
curl -fsS http://127.0.0.1:8020/health
```

Au premier démarrage, créer l’unique administrateur depuis le terminal. La commande demande le mot de passe sans l’afficher.

```bash
docker compose exec backend python -m src.backend.auth
```

Ouvrir [PulmoGuard](http://127.0.0.1:8020/) et se connecter avec ce compte. Dans **Comptes médecins**, créer les comptes nominatifs. Cliquer sur un médecin pour consulter ses dossiers, leurs conversations et leurs radiographies en lecture seule. Les dossiers déjà présents avant l’ajout des comptes sont accessibles dans **Dossiers à attribuer**. Les attribuer au médecin concerné pour qu’ils apparaissent dans son espace.

L’administrateur peut aussi réinitialiser le mot de passe d’un médecin, désactiver ou réactiver son compte, transférer un dossier et lire le **Journal** des consultations et des actions. Chaque utilisateur change son mot de passe dans **Mon compte**. Si l’administrateur a perdu le sien, lancer `docker compose exec backend python -m src.backend.auth reset`.

Se connecter avec un compte médecin, créer un dossier fictif puis joindre un DICOM. Pour tester le RAG, poser par exemple **« Que dit le guide BTS sur le suivi après la sortie pour un pneumothorax ? »**. La réponse textuelle et les extraits documentaires apparaissent dans le chat. Le médecin peut ensuite rédiger le **compte rendu** de l’examen, l’enregistrer en brouillon, le valider et le télécharger en PDF. Un compte rendu validé n’est plus modifiable.

Pour activer le sélecteur d’exemples, renseigner `PULMOGUARD_DEMO_DATASET` avec le chemin local du dossier contenant les DICOM de référence, puis relancer le backend. L’import de DICOM dans le chat fonctionne indépendamment de ce sélecteur.

## Architecture

```mermaid
flowchart TD
    UI["React / TypeScript"] --> API["FastAPI"]
    API --> DB["PostgreSQL · dossiers, discussions, examens"]
    API --> W["Worker vision"]
    W --> V8["V8 · classification"]
    W --> V9["U-Net V9 · masque"]
    W --> REG["V7b_ft · estimation de surface"]
    V8 --> FILTRE["Filtre du masque"]
    V9 --> FILTRE
    API --> G["LangGraph · planificateur"]
    G --> VA["Agent vision · lecture des résultats enregistrés"]
    VA --> DB
    G --> MCP["MCP stdio · outils documentaires"]
    MCP --> Q["Qdrant · BM25 et vecteurs BGE-M3"]
    Q --> E["Sélection des preuves"]
    E --> L["Ollama · rédaction en français"]
    L --> VER["Vérificateur · réponse et passages cités"]
    VER --> API
```

**Parcours vision.** L’import crée un examen lié à la discussion. Le DICOM est conservé dans un volume local et un worker calcule les résultats à partir de la même image. La galerie de la discussion donne accès à l’original, au masque affiché et aux sorties de chaque modèle. Le filtre de segmentation réutilise le score calculé par V8. Le régresseur calcule sa propre estimation depuis l’image. La visibilité du masque et la classe prédite ont des seuils distincts.

**Parcours documentaire.** Le planificateur reçoit la question et les six derniers messages. Il choisit les agents avec le modèle de langage et revient à des règles fixes si celui-ci est indisponible. L’agent vision relit les résultats enregistrés en base, signale un score proche du seuil ou un écart entre les deux surfaces, et ne recalcule rien. Le vérificateur compare la réponse aux passages cités et affiche ses réserves. Il ne réécrit pas la réponse. Le chemin documentaire peut utiliser une session MCP stdio réutilisée par le backend. Qdrant retrouve les passages, l’Evidence Builder les sélectionne et Ollama rédige la réponse. Le contrôle des citations relie les références au contenu transmis au modèle. En cas de délai dépassé, le chat peut restituer les passages retrouvés.

### De l’envoi d’une radiographie à son affichage

1. **Dossier et conversation.** FastAPI crée le dossier et sa première conversation dans la même transaction PostgreSQL. L’interface rattache chaque texte et pièce jointe à la discussion ouverte.
2. **Contrôle du fichier.** Le serveur lit le fichier par blocs, impose une limite de **15 Mio**, calcule son empreinte SHA-256 et contrôle que les pixels DICOM sont lisibles. Il prépare un aperçu PNG. Un fichier trop volumineux reçoit un statut **413** et un format non pris en charge un **422**.
3. **Mise en file.** Un premier envoi crée un examen en attente. Pour le même fichier dans le même dossier, le backend réutilise l’examen quand la révision du pipeline correspond. La pièce jointe est enregistrée dans l’historique de la conversation.
4. **Inférence asynchrone.** Le worker réserve l’examen avec PostgreSQL, décode la radio et exécute les trois étapes successivement. Il enregistre l’état de chaque sortie. Si une sortie est indisponible, il poursuit les étapes possibles. Une relance réutilise les sorties valides et traite celles qui manquent.
5. **Masque.** V9 produit des scores pixel par pixel. À partir de **0,30**, le pixel appartient à la zone candidate. Le filtre de taille retire les composantes connexes de moins de **128 pixels** sur la grille **384 × 384**. Le filtre V8 peut ensuite mettre à zéro le masque entier si le score de la radio est sous **0,0555**. La couleur verte représente la superposition transformée par cette chaîne.
6. **Restitution.** React interroge périodiquement les examens en cours, puis affiche la classe et le score V8, l’aperçu avec masque filtré et les deux mesures de surface. La surface issue du masque compte les pixels colorés. La surface de régression vient de la sortie numérique de V7b_ft. Les fichiers d’examen restent dans le volume local et les métadonnées sont stockées dans PostgreSQL.

Cette chaîne utilise les checkpoints du manifeste et tourne sans appel à Ollama pendant l’analyse vision. Le chemin vision-langage est optionnel et demande une autorisation de transmettre l’aperçu lorsqu’il est activé. [Implémentation des examens](src/backend/exams.py) · [Worker et inférences](src/backend/imaging.py) · [Modèles PostgreSQL](src/backend/models.py)

Les détails d’intégration figurent dans le [guide de l’application](README_IMPLEMENTATION.md), le [guide agentique](README_AGENTIC.md) et la [configuration MCP](configs/mcp/README.md).

## Données vision

Le corpus annoté utilisé provient du dataset **SIIM–ACR Pneumothorax Segmentation**. Il comprend **10 675 radiographies DICOM**. Le CSV `train-rle.csv` associe chaque image à son annotation. Une valeur `-1` correspond à une image négative. Dans les cas positifs, le RLE permet de reconstruire les pixels de la zone. Les annotations multiples d’une radio sont fusionnées en un masque binaire.

| Partition | Radios | Positives | Négatives | Usage |
|---|---:|---:|---:|---|
| Entraînement | 7 472 | 1 665 | 5 807 | Ajuster les poids |
| Validation | 1 601 | 357 | 1 244 | Choisir les checkpoints, seuils et réglages |
| Test interne | 1 602 | 357 | 1 245 | Évaluer les configurations retenues |

Le découpage est stratifié par classe avec une graine de 42. Les identifiants d’image des trois partitions locales sont disjoints. La préparation lit et normalise le DICOM monochrome, conserve les proportions lors du redimensionnement et prépare les cibles adaptées à chaque tâche. Une transformation géométrique est appliquée de la même façon à la radio et au masque. L’interpolation au plus proche voisin préserve les valeurs binaires du masque. La cible de régression correspond à la surface du masque annoté relativement à la surface de l’image.

### Du fichier DICOM aux entrées des modèles

1. **Indexation.** Le pipeline associe le nom du DICOM sans son extension à l’identifiant de l’image. Il refuse les identifiants ambigus. Les annotations sont regroupées par image avant la création des partitions afin qu’une radio avec plusieurs lignes RLE n’apparaisse qu’une fois dans le découpage.
2. **Décodage des pixels.** `pydicom` lit les pixels et vérifie leur forme par rapport à `Rows` et `Columns`. Le pipeline accepte les modes monochromes `MONOCHROME1` et `MONOCHROME2`. Il applique les tables de transformation DICOM lorsqu’elles sont disponibles, normalise les valeurs sur `[0, 1]` et inverse les images `MONOCHROME1` pour harmoniser leur affichage.
3. **Décodage des annotations.** Le RLE SIIM emploie des couples **décalage relatif, longueur**. Le premier segment commence au décalage indiqué et le suivant repart de la fin du précédent. Le masque est reconstruit colonne par colonne. Une annotation `-1` donne un masque vide. Lorsque plusieurs annotations existent, leur union conserve les recouvrements une seule fois.
4. **Redimensionnement.** Image et masque gardent les mêmes proportions et sont centrés sur une grille complétée par des zéros. L’image utilise une interpolation bilinéaire et le masque le plus proche voisin. La classification finale traite des entrées de **384 × 384**. U-Net V9 a été entraîné à **256 × 256** puis évalué sur une grille de **384 × 384**.
5. **Cibles.** Le classifieur apprend une étiquette par radio. U-Net apprend une étiquette par pixel. Le régresseur apprend `100 × pixels annotés / pixels de la radio`, recalculé à partir du masque transformé quand une copie augmentée modifie la géométrie.

Le [code DICOM](src/vision/data/dicom.py), le [décodeur RLE](src/vision/data/annotations.py) et les [chargeurs](src/vision/data/dataloaders.py) permettent de reproduire ce parcours. Le découpage actuel est vérifié par identifiant d’image. Une séparation par patient reste à établir.

[Audit du dataset](docs/vision_dataset_audit.md) · [Prétraitement et contrôles](docs/vision_preprocessing.md) · [Notebooks d’illustration](notebooks/vision/README.md)

## Les trois phases expérimentales

Les expériences sont regroupées par stratégie de préparation et de modélisation. Les identifiants de versions relient les résultats aux fichiers YAML et aux checkpoints.

### Phase 1 — Référence sur le train d’origine

Les premières expériences utilisent les radios de la partition train sans export augmenté dédié. Le classifieur de référence appliquait déjà des transformations pendant le chargement. Pour la segmentation, les premiers essais étudient notamment la résolution et la fonction de perte, puis un U-Net avec encodeur ResNet18 devient la référence. Pour la régression, les premiers essais comparent l’apprentissage de la tête seule et l’ajustement du dernier bloc de ResNet18.

#### Classification sur les DICOM d’origine

Le ResNet18 préentraîné sur ImageNet reçoit un canal gris. Dans la stratégie utilisée, la première convolution remplace ses trois entrées RVB par un seul canal, initialisé avec la moyenne des poids des trois canaux. Après l’extraction des caractéristiques, une couche linéaire produit un logit par radio. Une sigmoïde convertit le logit en score entre 0 et 1. La BCE pondérée donne davantage de poids aux exemples positifs. Le choix du checkpoint s’appuie sur la ROC-AUC de validation, puis un seuil convertit le score en classe.

| Essai sur le train d’origine | Transformation pendant l’entraînement | ROC-AUC sur la validation |
|---|---|---:|
| Référence, 256 × 256 | Gain aléatoire de 0,95 à 1,05 et décalage d’intensité de −0,02 à +0,02 sur l’image normalisée | 0,905 |
| Affinage progressif, 256 × 256 | Luminosité et contraste ±10 %, rotation ±5°, translation ±3 %, zoom de 0,95 à 1,05 | 0,904 |
| Référence à résolution supérieure, 384 × 384 | Gain et décalage d’intensité de la référence | 0,908 |

Dans l’affinage progressif, la tête est entraînée seule pendant trois époques au taux de `1e-4`. Le réseau est ensuite dégelé au taux de `3e-5`. Plusieurs réglages changent simultanément, donc cette comparaison évalue la recette complète. [Configurations des références](configs/classification.yaml) · [Affinage progressif](configs/classification_v2.yaml)

#### Segmentation sur les DICOM d’origine

U-Net réduit la résolution dans l’encodeur, puis la reconstruit dans le décodeur. Les connexions entre niveaux transmettent les détails spatiaux. Les essais portent sur un U-Net simple à **256** puis **384 pixels**, sur une perte combinant BCE et Tversky, puis sur l’utilisation d’un encodeur ResNet18 préentraîné. À grille d’évaluation, seuil pixel et taille minimale identiques, les Dice moyens sur positives de validation sont **0,298**, **0,271**, **0,266** et **0,344** respectivement. Le modèle à encodeur ResNet18 devient la référence des essais d’augmentation.

#### Régression sur les DICOM d’origine

Le modèle reprend les caractéristiques apprises par le classifieur V3B et remplace sa tête par une sortie de surface. Dans le premier essai, l’encodeur est gelé et seule la tête est entraînée. Dans le second, le dernier bloc résiduel et la tête sont ajustés. La **MAE équilibrée** de validation passe de **0,559** à **0,451 point**. Ce second essai devient le comparateur de la campagne sur données augmentées. [Comparaisons sur validation](docs/vision_v7_rapport.md#7-bis-comparaison-de-toutes-les-versions-validation-m%C3%AAme-m%C3%A9thode-pour-toutes)

### Phase 2 — Essais de contraste local avec CLAHE

CLAHE renforce le contraste local des radios. On a testé son application pendant le chargement du train, puis préparé des exports hors ligne. Les variantes géométriques restent associées au masque de la même radio.

| Expérience | Composition du train | Tâches évaluées |
|---|---|---|
| CLAHE pendant le chargement | Application sur 30 % des chargements du train original pour le classifieur V3B | Classification |
| CLAHE et géométrie partielle | 7 472 PNG, dont 5 230 CLAHE seuls et 2 242 avec rotation et zoom en plus | Classification |
| CLAHE et copies tournées | 14 944 PNG, une variante CLAHE et une copie tournée par image source | Classification et segmentation |
| CLAHE seul | Sous-ensemble de 7 472 PNG du deuxième export | Segmentation |

Les exports CLAHE évalués n’ont pas amélioré la référence sur toutes les métriques. V3B a été retenu comme comparateur de classification et V4 comme comparateur de segmentation pour la campagne suivante. Les comparaisons CLAHE de cette phase concernent la classification et la segmentation. [Résultats des essais CLAHE](output/pdf/PulmoGuard_Resume_datasets_CLAHE.pdf)

#### Comment chaque augmentation CLAHE a été appliquée

1. **CLAHE pendant l’entraînement.** Une fois la radio redimensionnée, le chargeur tire un nombre aléatoire à chaque chargement. Avec **30 %** de probabilité, il convertit temporairement les pixels en 8 bits, applique CLAHE avec un `clipLimit` de **2,0** et une grille de **8 × 8** tuiles, puis remet l’image sur `[0, 1]`. Le gain et le décalage d’intensité restent actifs. CLAHE limite l’amplification des histogrammes locaux. Le masque garde les mêmes coordonnées.
2. **CLAHE et géométrie sur 30 % du train.** L’export applique CLAHE à chaque radio. Il choisit environ 30 % de chaque classe avec la graine **42**, puis applique à ce sous-ensemble une rotation tirée dans **[−5°, +5°]** et un zoom dans **[0,95, 1,05]**. Une seule image exportée représente chaque radio source. Le code utilise la même matrice affine pour l’image et le masque. Il écarte un tirage si la boîte de la zone sort du cadre ou si le masque devient vide.
3. **CLAHE avec une copie tournée pour chaque radio.** Le second export garde une version CLAHE seule et crée une seconde version dont l’angle a une amplitude de **1° à 5°**, avec un signe choisi au hasard. Le facteur de zoom vaut **1,0**. Si les tirages ne conservent pas la zone dans le cadre, le code agrandit la toile pour garder le masque. Le manifeste indique pour chaque variante l’identifiant source, l’angle, le zoom, le cadre et la surface transformée.
4. **Sous-ensemble CLAHE seul.** Un manifeste référence seulement les versions non tournées du second export. Cela permet de comparer les **7 472** images CLAHE et le jeu de **14 944** images avec copies tournées, en réutilisant les mêmes fichiers de base.

Pour les entraînements à partir des exports, le chargeur lit les PNG déjà transformés. Les options d’augmentation en ligne sont désactivées dans les configurations de classification qui utilisent ces manifestes. [Code des exports CLAHE](src/vision/pipelines/export_augmented_train.py) · [Réglage du classifieur CLAHE en ligne](configs/classification_v3b.yaml)

#### Résultats des essais CLAHE

| Expérience | Métrique sur la validation | Lecture du résultat |
|---|---:|---|
| Classifieur sans CLAHE à 384 × 384 | ROC-AUC 0,908 | Point de comparaison du CLAHE en ligne |
| Classifieur avec CLAHE en ligne | ROC-AUC 0,910 | Meilleur classement de cette phase |
| Classifieur sur l’export à géométrie partielle | ROC-AUC 0,889 | Le passage à cet export dégrade la ROC-AUC |
| Classifieur sur l’export avec copies tournées | ROC-AUC 0,895 | Gain face au premier export, encore sous la référence |
| U-Net de référence sur le train d’origine | Dice 0,344 | 31 positives sans masque, 778 négatives avec un masque |
| U-Net sur l’export avec copies tournées | Dice 0,180 | 181 positives sans masque, 346 négatives avec un masque |
| U-Net sur le sous-ensemble CLAHE seul | Dice 0,254 | 106 positives sans masque, 402 négatives avec un masque |

La baisse des fausses alertes de segmentation s’accompagne ici d’une forte hausse des positives sans masque. La campagne suivante vise à améliorer le recouvrement tout en suivant ces deux compteurs. [Tableaux détaillés](docs/vision_v7_rapport.md#7-bis-comparaison-de-toutes-les-versions-validation-m%C3%AAme-m%C3%A9thode-pour-toutes)

### Phase 3 — Augmentation hors ligne et modèles retenus

L’export V7 applique la rotation (±7°), le zoom (0,90 à 1,10) et la translation (±5 %) à la radio et au masque. La luminosité et le contraste (facteurs entre 0,85 et 1,15) changent sur la radio. Le pipeline retente la géométrie si plus de 2 % de la zone annotée sort du cadre. La recette V7 exclut CLAHE et réserve les copies au train.

| Manifeste | Composition | Total |
|---|---|---:|
| V7a | Original et trois copies de chaque radio | 29 888 |
| V7b | V7a avec trois copies supplémentaires pour chaque positive | 34 883 |

#### Fabrication et contrôle des copies

| Transformation | Tirage | Image | Masque |
|---|---|---|---|
| Rotation | Angle uniforme de −7° à +7° | Oui | Même angle |
| Zoom | Facteur uniforme de 0,90 à 1,10 | Oui | Même facteur |
| Translation | Horizontalement et verticalement jusqu’à ±5 % | Oui | Même déplacement |
| Luminosité | Multiplication des pixels par un facteur de 0,85 à 1,15 | Oui | Aucun changement |
| Contraste | Écart à la moyenne multiplié par un facteur de 0,85 à 1,15 | Oui | Aucun changement |

L’original normalisé est enregistré comme copie zéro. Pour chaque autre copie, `change_intensity` applique la luminosité puis le contraste autour de la moyenne, arrondit les valeurs et les borne entre 0 et 255. `change_geometry` compose la rotation, le zoom et la translation dans une transformation affine commune. Le masque est d’abord projeté sur une toile plus grande pour comparer sa surface totale à la portion restée dans le cadre. Au-delà de **2 %** hors du cadre, le code recommence le tirage de géométrie, avec un maximum de **200 essais**.

Les tirages utilisent la graine, l’index de la radio et le numéro de copie. Les copies 1 à 3 d’une image sont donc communes aux deux manifestes. **V7a** conserve **6 660 positives** et **23 228 négatives**, soit environ **22 %** de positives. **V7b** contient **11 655 positives** et les mêmes **23 228 négatives**, soit environ **33 %** de positives. Le pipeline enregistre les radios et masques en PNG, avec les coordonnées de transformation et la cible de surface dans les manifestes. `--verify` contrôle les totaux, l’alignement, la couverture des fichiers et l’absence d’identifiants de validation ou de test dans l’export. [Configuration V7](configs/augmentation_v7.yaml) · [Code de génération et de vérification](src/vision/pipelines/export_augmented_dataset.py)

#### Entraînement et choix final par tâche

- **Classification.** V8 utilise ResNet18 sur V7b. Le dropout, le weight decay, le taux d’apprentissage réduit et le label smoothing répondent au surapprentissage observé dans les essais précédents. La perte d’entraînement est une BCE pondérée.
- **Segmentation.** V9 utilise un U-Net avec encodeur ResNet18 sur V7a. La BCE s’applique à toutes les radios et le terme Dice aux positives. Cette modification vise l’effondrement vers des masques vides. Le filtre V8 réduit ensuite les colorations sur les négatives.
- **Régression.** V7b_ft reprend un ResNet18 initialisé à partir du classifieur V3B, avec une phase d’apprentissage de la tête sur V7b, puis un ajustement de la tête et de `layer4`. La perte de Huber pondérée compare l’estimation à la surface annotée.

| Comparaison sur la validation | Observation et décision |
|---|---|
| Classification sur V7a puis sur V7b | La ROC-AUC vaut **0,918** sur le train augmenté équilibré comme l’original et **0,928** avec le suréchantillonnage des positives. La perte de validation remonte en fin d’entraînement sur ces premiers essais. |
| Régularisation du classifieur sur V7b | Le dropout passe de **0,2 à 0,5**, le weight decay de **0,0001 à 0,01**, le learning rate de **1e-4 à 3e-5** et le label smoothing de **0 à 0,05**. Les cibles d’entraînement deviennent **0,025** et **0,975**. V8 obtient **0,925** de ROC-AUC et une log loss de **0,308**, contre **0,689** pour l’essai V7b de classification. |
| Segmentation initiale sur données augmentées | Les premiers entraînements obtiennent jusqu’à **0,456** de Dice en validation avant un effondrement vers des masques vides. Réduire le learning rate retarde le problème. |
| Correction de la perte de segmentation | V9 conserve le train V7a. Son terme Dice porte sur les positives et la BCE par pixel porte sur tous les exemples. Deux validations par époque permettent de retenir le checkpoint de l’époque **7,5**. Le Dice atteint **0,482** avec **6 positives sans masque** et **831 fausses alertes**, ce qui motive l’évaluation du filtre. |
| Régression sur V7a et V7b | Avec la tête seule, la MAE équilibrée reste autour de **0,535–0,537 point**. Avec affinage du dernier bloc, elle atteint **0,420** sur V7a et **0,419** sur V7b. V7b_ft donne aussi la meilleure MAE de validation sur les positives de ces deux variantes (**0,734 point**). |

La perte **Huber** utilise une forme quadratique pour une erreur jusqu’à **1 point** et une forme linéaire au-delà. Les radios positives reçoivent une pondération spécifique à l’entraînement. En évaluation, la MAE équilibrée est la moyenne de la MAE des positives et de celle des négatives. Une sous-estimation moyenne de la surface apparaît sous forme de biais négatif.

Le [rapport expérimental](docs/vision_v7_rapport.md) détaille les réglages, la logique de sélection et les comparaisons entre versions.

### Versions et fichiers de configuration

Chaque ligne renvoie au fichier YAML de la version. Les versions retenues dans l’application sont **V8**, **V9 filtré par V8** et **V7b_ft**.

| Classification | Entraînement |
|---|---|
| [V1](configs/classification.yaml) | Référence à 256 × 256 avec augmentation d’intensité |
| [V2](configs/classification_v2.yaml) | Augmentation géométrique et photométrique, entraînement de la tête puis dégel du réseau |
| [V3A](configs/classification_v3a.yaml) | Entrée 384 × 384 avec augmentation d’intensité |
| [V3B](configs/classification_v3b.yaml) | Entrée 384 × 384 et CLAHE en ligne sur 30 % des chargements |
| [V4](configs/classification_v4.yaml) | Premier export PNG avec CLAHE sur chaque radio et rotation plus zoom sur une partie |
| [V5](configs/classification_v5.yaml) | Deuxième export PNG avec une copie tournée par radio |
| [V7a](configs/classification_v7a.yaml) | Train augmenté V7a : original et trois copies transformées par radio (29 888 images, 22 % de malades) |
| [V7b](configs/classification_v7b.yaml) | Train augmenté V7b : six copies par radio malade (34 883 images, 33 % de malades) |
| [V8](configs/classification_v8.yaml) | Train V7b, dropout 0,5, weight decay 0,01, taux 3e-5 et label smoothing 0,05 |

| Segmentation | Entraînement |
|---|---|
| [V1](configs/segmentation_v1.yaml) | U-Net simple à 256 × 256, perte BCE + Dice |
| [V2](configs/segmentation_v2.yaml) | U-Net simple à 384 × 384, perte BCE + Dice |
| [V3](configs/segmentation_v3.yaml) | U-Net simple à 256 × 256, perte BCE + Tversky |
| [V4](configs/segmentation_v4.yaml) | Encodeur ResNet18 préentraîné, entrée 256 × 256, perte BCE + Dice |
| [V5](configs/segmentation_v5.yaml) | Architecture V4 entraînée sur les 14 944 PNG et masques du deuxième export |
| [V6](configs/segmentation_v6.yaml) | Architecture V4 entraînée sur les 7 472 PNG et masques CLAHE seuls |
| [V7a2](configs/segmentation_v7a2.yaml) | Architecture V4 entraînée sur le train augmenté V7a, taux 1e-4 |
| [V9](configs/segmentation_v9.yaml) | V7a2 avec le terme Dice calculé sur les radios positives seulement, ce qui évite l'effondrement vers des masques vides |

| Régression | Entraînement |
|---|---|
| [V1](configs/regression_v1.yaml) | Initialisation à partir du classifieur V3B, encodeur gelé et entraînement de la tête de régression |
| [V2](configs/regression_v2.yaml) | Reprise de V1 et ajustement de la dernière couche résiduelle avec un taux d’apprentissage distinct |
| [V7b](configs/regression_v7b.yaml) · [V7b_ft](configs/regression_v7b_ft.yaml) | Recette V1 puis V2, entraînée sur le train augmenté V7b |

Gains mesurés sur le test face aux versions précédentes, avec un intervalle de confiance à 95 % : ROC-AUC **+0,016** [+0,002 ; +0,029] pour V8 face à V3B, Dice **+0,104** [+0,081 ; +0,127] pour V9 filtré face à V4, MAE équilibrée **−0,036 point** [−0,062 ; −0,012] pour V7b_ft face à V2. [Rapport V7/V8/V9](docs/vision_v7_rapport.md)

## Résultats sur le test interne

Les chiffres s’appuient sur **1 602 radios**, dont **357 positives** et **1 245 négatives**. Les seuils des configurations retenues proviennent de la validation. Une fausse alerte de classification est une radio négative classée positive. En segmentation, le compteur indique une radio négative où un masque est présent.

| Tâche et configuration | Résultats |
|---|---|
| **Classification V8** au seuil 0,1265 | ROC-AUC **0,9165**, PR-AUC **0,7947**, rappel **86,6 %**, spécificité **84,1 %**, F1 **0,7153**. Matrice de confusion : **309 VP**, **48 FN**, **198 FP**, **1 047 VN**. |
| **Segmentation V9 seule** | Dice **0,4834** sur les positives, **7** positives sans masque, **842** négatives avec un masque. |
| **Segmentation V9 avec filtre V8** | Dice **0,4644**, **24** positives sans masque, **413** négatives avec un masque. Le score V8 utilisé par le filtre a pour seuil **0,0555**. |
| **Régression V7b_ft** | MAE globale **0,2406 point**, MAE équilibrée **0,4322 point**, MAE sur positives **0,7779 point**, biais sur positives **−0,4466 point**. |

Le filtre retire **429** fausses colorations entre V9 seul et V9 filtré, et **17** radios positives supplémentaires se retrouvent sans masque. Le Dice mesure le recouvrement avec le masque annoté, et la MAE mesure un écart absolu moyen en points de pourcentage de la surface de la radio. [Registre des métriques et des checkpoints](configs/agentic_model_reference.json)

### Pourquoi ces configurations ont été retenues

- **Classement puis décision avec V8.** La ROC-AUC compare le classement des scores indépendamment d’un seuil. Sur le test, elle passe de **0,901** pour V3B à **0,9165** pour V8. Le seuil **0,1265** correspond à un objectif de rappel d’environ 90 % sur la validation. Il donne **86,6 %** sur le test. Le seuil optimisant le F1 en validation, **0,30**, donne **73,1 %** de rappel et **104** fausses alertes sur le test. Ce point de comparaison montre l’effet du choix de seuil. La moyenne des trois classifieurs V3B, V7b et V8 obtient une ROC-AUC de **0,923**, avec **198** fausses alertes et **49** cas ratés à son point de fonctionnement évalué. Le parcours de l’application utilise V8 pour produire la classe et fournir le score au filtre de masque.
- **Localisation avec V9 filtré.** La référence de segmentation a un Dice de **0,361** et **773** masques sur les négatives du test. V9 filtré obtient **0,4644** et **413** de ces masques. V9 seul conserve un Dice légèrement supérieur (**0,4834**) et laisse moins de positives sans masque, au prix de **842** masques sur des négatives. Le filtre était réglé pour laisser passer environ **97 %** des positives sur la validation. Ce taux décrit le réglage du filtre sur la validation. Le nombre de masques du test dépend aussi de la prédiction d’U-Net.
- **Surface avec V7b_ft.** La MAE équilibrée du test passe de **0,468** avec la référence V2 à **0,432** point. La MAE sur positives passe de **0,857** à **0,778** point. Sur les petites zones, V2 reste meilleur avec **0,267** point contre **0,332**. La décision suit le critère d’erreur équilibrée et tient compte du gain sur les positives.

[Résultats et protocole du test final](docs/vision_v7_rapport.md#7-test-final-1-602-radios-357-malades-%C3%A9valuation-unique)

### Lire les métriques

| Indicateur | Calcul ou interprétation |
|---|---|
| Sensibilité ou rappel | `VP / (VP + FN)`. Part des radios positives correctement détectées. |
| Spécificité | `VN / (VN + FP)`. Part des radios négatives correctement classées. |
| Précision | `VP / (VP + FP)`. Part des alertes qui correspondent à une annotation positive. |
| F1 | Moyenne harmonique de la précision et du rappel à un seuil donné. |
| ROC-AUC et PR-AUC | Métriques calculées sur les scores en balayant les seuils. La PR-AUC met l’accent sur le compromis précision-rappel dans ce corpus déséquilibré. |
| Dice et IoU | Le Dice est `2 × intersection / (surface prédite + surface annotée)`. L’IoU est `intersection / union`. Les deux mesurent la superposition du masque à l’annotation. |
| MAE équilibrée | Moyenne de l’erreur absolue moyenne des positives et de celle des négatives. Les deux classes ont le même poids dans cette mesure. |

Pour comparer certaines versions sur les mêmes radios, le rapport utilise un **bootstrap apparié à 2 000 tirages**. Chaque tirage rééchantillonne les mêmes images pour les deux modèles, puis recalcule leur écart. Un intervalle qui inclut zéro laisse une incertitude sur le sens du gain.

## Recherche documentaire

1. **Préparation du corpus.** Les huit PDF BTS 2023 sont extraits par Docling et regroupés en **548 passages** liés à un document, une page et une section.
2. **Compréhension de la requête.** Le planificateur distingue les demandes de résultats vision, les questions documentaires et les demandes mixtes. Il complète une question de suite avec le sujet des messages précédents. La normalisation prépare des termes de recherche adaptés au corpus.
3. **Récupération.** BGE-M3 produit les embeddings. Qdrant combine la recherche dense et BM25 par fusion RRF sur le chemin hybride.
4. **Sélection des preuves.** Le parcours web examine jusqu’à **40 candidats**. Le filtre de pertinence, la déduplication et MMR aident à retenir jusqu’à **5 extraits**.
5. **Réponse sourcée.** Ollama rédige un texte en français avec un plafond de **384 jetons de génération**. L’interface affiche les citations et les passages consultés. La vérification des références contrôle leur rattachement aux extraits fournis.

Le pipeline RAG autonome propose aussi des modes de recherche directe et un reranker Jina optionnel. Les métriques du jeu documentaire historique décrivent la configuration évaluée à l’époque. [Architecture RAG](docs/rag_architecture.md) · [Protocole d’évaluation documentaire](docs/rag_validation.md)

### Indexation et recherche

- **Extraction et découpage.** Docling extrait les PDF du guide, du résumé, des parcours et des annexes. Le corpus documenté comporte **134 pages** et **548 passages** regroupés par page et section. Chaque passage conserve son texte et ses métadonnées. Cela permet de montrer l’extrait et de retrouver la page du PDF.
- **Recherche dense.** BGE-M3 transforme chaque passage en vecteur de **1 024 dimensions** à l’indexation. Lors d’une question, le même modèle transforme la requête en vecteur pour rapprocher textes et questions sémantiquement similaires.
- **Recherche lexicale.** BM25 exploite les mots du texte, notamment les termes médicaux, noms de techniques et formulations précises. La recherche hybride calcule les deux classements puis les fusionne avec RRF, qui favorise les passages bien placés dans plusieurs listes.
- **Distribution des tâches.** Le chat route les demandes de résultats d’examen, de métriques, de recherche documentaire et, si activée, de description vision-langage. Une demande mixte peut lancer les outils indépendants en parallèle. La recherche documentaire conserve son graphe propre pour la consultation directe d’une page et la recherche de passages.

### Sélection des preuves, rédaction et affichage

1. **Normaliser la requête.** Le chemin web exploite des règles bilingues pour améliorer la recherche dans le corpus anglais. Il applique le périmètre d’un document ou d’une annexe quand la demande le précise. Une demande explicite d’afficher une page peut utiliser le texte extrait de cette page.
2. **Écarter les passages hors sujet.** Les requêtes cliniques privilégient les passages qui répondent au sujet demandé, par exemple une recommandation de suivi plutôt qu’une page de correspondance. Le guide BTS couvre aussi l’infection et le cancer de la plèvre : ces passages sont écartés quand la question ne les mentionne pas. La comparaison de textes élimine les doublons exacts. Un échec de recherche peut déclencher une tentative lexicale.
3. **Diversifier avec MMR.** Quand assez de candidats restent, MMR équilibre la pertinence d’un passage et sa similarité avec les passages déjà sélectionnés. Une question portant sur deux étapes peut ainsi récupérer des extraits sur chacune. Le nombre final dépend des passages pertinents disponibles.
4. **Rédiger avec les extraits.** Le modèle reçoit la question et le texte numéroté des passages. Le prompt lui demande de reprendre les conditions et les délais énoncés par les sources, de répondre point par point et d’associer chaque point à une citation. Le profil web utilise une fenêtre de **3 072 jetons** et un plafond de **384 jetons de sortie**.
5. **Contrôler et restituer.** Le graphe vérifie que les identifiants cités correspondent aux passages transmis. L’interface présente le texte, les citations, les extraits et les liens PDF. En cas de synthèse indisponible, les passages trouvés restent consultables.

La session MCP persistante évite de relancer le processus documentaire à chaque question. Le backend transmet les paramètres à l’outil MCP, puis récupère le texte et ses références. Ollama reste responsable de l’inférence de langage. [Nœuds du graphe documentaire](src/rag/document_graph.py) · [Filtre de pertinence](src/rag/evidence.py) · [Client MCP](src/backend/mcp_client.py) · [Prompt de rédaction](prompts/agentic/documentary_answer.md)

### Ce qui a été évalué

Le jeu de recherche historique comportait **10 questions en français**. Les configurations testées ont obtenu un **Hit@6 de 100 %** sur ces dix questions. Le **MRR@6** était de **0,692** en BM25, **0,900** en dense, **0,817** en hybride et **0,883** en hybride avec Jina et MMR. Hit@6 indique la présence d’un passage attendu parmi les six premiers. Le MRR mesure à quel rang arrive le premier passage attendu. Ces résultats évaluent la récupération sur ce petit jeu. Le chat web a ensuite été mesuré sur **40 questions** : le bon agent est choisi dans **40 cas contre 30 avant**, et le passage attendu est retrouvé pour **23 questions documentaires sur 23 contre 20**. Ce jeu a servi aux réglages. Sur dix questions de contrôle, le résultat reste à **9 sur 10**. La fidélité clinique des réponses n’a pas été évaluée par un médecin. [Résultats de la validation documentaire](docs/rag_validation.md)

## Reproduire les expériences

### Préparer les données et l’environnement vision

Placer `dicom-images-train/` et `train-rle.csv` sous le même dossier SIIM–ACR.

```bash
python3.11 -m venv .venv-vision
source .venv-vision/bin/activate
python -m pip install -r vision/requirements.txt
export VISION_DATASET_DIR="$HOME/Datasets/pulmoguard-vision"
python -m src.vision.pipelines.prepare_data
```

### Reconstruire les exports expérimentaux

```bash
python -m src.vision.pipelines.export_augmented_train \
  --output "$HOME/Datasets/pulmoguard-train-clahe-v1"

python -m src.vision.pipelines.export_augmented_train --paired-rotation \
  --output "$HOME/Datasets/pulmoguard-train-clahe-rotation-pairs"

python -m src.vision.pipelines.export_augmented_dataset --preview \
  artifacts/vision/augmentation_v7/preview.png
python -m src.vision.pipelines.export_augmented_dataset
python -m src.vision.pipelines.export_augmented_dataset --verify
```

Les commandes CLAHE reproduisent la phase exploratoire. Les commandes V7 reconstruisent les manifestes utilisés dans les entraînements finaux. Les exports complets mobilisent davantage d’espace disque et du temps de calcul.

### Entraînement et évaluation

Les configurations fixent les manifestes, paramètres, checkpoints d’entrée et fichiers de sortie. Pour reproduire les entraînements en conservant les checkpoints distribués, utiliser un espace de travail séparé.

```bash
python -m src.vision.pipelines.train_classification --config configs/classification_v8.yaml
python -m src.vision.pipelines.train_segmentation --config configs/segmentation_v9.yaml
python -m src.vision.pipelines.train_regression --config configs/regression_v7b.yaml
python -m src.vision.pipelines.train_regression --config configs/regression_v7b_ft.yaml
```

La première phase du régresseur s’appuie sur le classifieur V3B. La seconde reprend le checkpoint produit par la première. Pour évaluer le classifieur retenu à son seuil d’exploitation :

```bash
python -m src.vision.pipelines.evaluate_classification \
  --config configs/classification_v8.yaml --threshold 0.1264865547418594
```

Les comparaisons vision de la campagne finale sont détaillées dans le [rapport V7/V8/V9](docs/vision_v7_rapport.md). Les scripts de test dédiés à la segmentation et à la régression couvrent les versions historiques documentées dans leur aide. Le [guide vision](docs/vision_training.md) décrit le choix du seuil sur la validation.

### Démonstrations spécialisées

- **Vision avec Streamlit.** Après préparation du dataset et installation de `vision/requirements-demo.txt`, lancer `python -m streamlit run vision/streamlit_app.py --server.address 127.0.0.1 --server.port 8502`. Cette démo compare les checkpoints et les annotations de référence. [Guide de la démo vision](vision/DEMO.md)
- **RAG avec Streamlit.** Depuis un corpus indexé, lancer `docker compose up -d rag-ui` pour consulter le laboratoire documentaire. [Guide de la démo RAG](README_RAG.md)

## API de l’application

| Méthode et route | Action |
|---|---|
| `GET /health` | Vérifier la disponibilité du backend et de PostgreSQL |
| `POST /folders` | Créer un dossier et sa première conversation |
| `GET /folders/{folder_id}/conversations/{conversation_id}/messages` | Relire l’historique de la discussion |
| `POST /folders/{folder_id}/exams` | Envoyer un DICOM multipart à une discussion |
| `GET /folders/{folder_id}/conversations/{conversation_id}/exams` | Lister les radiographies de la discussion |
| `GET /folders/{folder_id}/exams/{exam_id}` | Lire l’état d’analyse et les résultats |
| `POST /folders/{folder_id}/exams/{exam_id}/retry` | Demander une relance des sorties à compléter |
| `GET /folders/{folder_id}/exams/{exam_id}/images/{kind}` | Obtenir un aperçu disponible pour cet examen |
| `POST /folders/{folder_id}/conversations/{conversation_id}/chat` | Poser une question dans la discussion |
| `GET /assistant/status` | Savoir si Ollama répond et si le modèle est installé |
| `GET`, `POST`, `PUT /folders/{folder_id}/exams/{exam_id}/report` | Lire, créer ou modifier le compte rendu |
| `POST /folders/{folder_id}/exams/{exam_id}/report/validate` | Valider et verrouiller le compte rendu |
| `GET /folders/{folder_id}/exams/{exam_id}/report/pdf` | Télécharger le compte rendu |
| `POST /auth/password` | Changer son mot de passe |
| `PATCH /admin/doctors/{doctor_id}` | Désactiver ou réactiver un médecin |
| `POST /admin/doctors/{doctor_id}/password` | Réinitialiser le mot de passe d’un médecin |
| `PATCH /admin/folders/{folder_id}/owner` | Attribuer ou transférer un dossier |
| `GET /admin/journal` | Lire le journal d’accès, avec filtres |
| `GET /documents/{doc_id}/pdf` | Ouvrir un document du corpus |

La documentation interactive est disponible dans [Swagger UI](http://127.0.0.1:8020/docs) quand l’application tourne.

### Exemple API avec un dossier fictif

```bash
api_url=http://127.0.0.1:8020
pg_cookie=$(mktemp)
python3 -c 'import getpass, json, sys; print("Identifiant médecin : ", end="", file=sys.stderr, flush=True); print(json.dumps({"username": input(), "password": getpass.getpass("Mot de passe : ")}))' |
  curl -fsS -c "$pg_cookie" "$api_url/auth/login" -H 'Content-Type: application/json' --data-binary @-
created=$(curl -fsS -b "$pg_cookie" "$api_url/folders" \
  -H 'Content-Type: application/json' \
  -d '{"first_name":"Essai","last_name":"PulmoGuard","date_of_birth":"2000-01-01"}')
folder_id=$(printf '%s' "$created" | python3 -c 'import json, sys; print(json.load(sys.stdin)["folder_id"])')
conversation_id=$(printf '%s' "$created" | python3 -c 'import json, sys; print(json.load(sys.stdin)["conversation_id"])')
thread_url="$api_url/folders/$folder_id/conversations/$conversation_id"

curl -fsS -b "$pg_cookie" "$thread_url/chat" \
  -H 'Content-Type: application/json' \
  -d '{"content":"Que dit le guide BTS sur la prise en charge conservatrice ?"}'
```

Avec un fichier DICOM de démonstration, on peut utiliser la même conversation.

```bash
dicom_path=/chemin/vers/exemple.dcm
exam=$(curl -fsS -b "$pg_cookie" "$api_url/folders/$folder_id/exams" \
  -F "conversation_id=$conversation_id" \
  -F "file=@$dicom_path")
exam_id=$(printf '%s' "$exam" | python3 -c 'import json, sys; print(json.load(sys.stdin)["id"])')
curl -fsS -b "$pg_cookie" "$api_url/folders/$folder_id/exams/$exam_id"
curl -fsS -X POST -b "$pg_cookie" "$api_url/auth/logout"
rm -f "$pg_cookie"
```

L’envoi reçoit **202**. La lecture suivante peut montrer un examen `queued` ou `running`, puis `complete` ou `partial` selon les résultats de l’analyse.

## Vérifications

```bash
python -m pip install -r requirements-dev.txt
python -m pytest tests/backend tests/rag tests/vision -q

npm --prefix web ci
npm --prefix web run build
```

Avec l’application démarrée et ses prérequis chargés, le script suivant vérifie le parcours au niveau de l’API à partir de dossiers fictifs.

```bash
python3 scripts/smoke_pulmoguard.py --username identifiant-medecin
```

Le script accepte un DICOM via `--dicom /chemin/vers/exemple.dcm`. Les tests applicatifs, les métriques des modèles et l’évaluation de la récupération documentaire mesurent des aspects différents. [Validation de l’application](docs/application_validation.md)

## Organisation du dépôt

| Chemin | Contenu |
|---|---|
| `src/vision/` | Données, modèles, entraînements et évaluations vision |
| `src/rag/` et `data/rag/` | Recherche documentaire, corpus et passages extraits |
| `src/backend/` et `backend/` | API FastAPI, worker vision, client MCP et migrations |
| `web/` | Interface React et configuration Vite |
| `configs/` et `prompts/agentic/` | Paramètres et consignes de génération |
| `models/` | Checkpoints sélectionnés, distribués par Git LFS |
| `artifacts/vision/` | Partitions, métriques et résultats d’exécution |
| `docs/`, `notebooks/`, `tests/` | Rapports, visualisations du prétraitement et tests |

Pour ajouter une expérience, documenter son manifeste de train, les paramètres modifiés, le critère de sélection sur validation et le checkpoint obtenu. Les chemins des DICOM et les données propres à une installation restent dans sa configuration locale.

## Périmètre et limites

L’évaluation vision repose sur un test interne issu du même corpus que l’entraînement. La mesure de surface concerne la projection radiographique en deux dimensions. Le prototype utilise des dossiers locaux et l’accès applicatif actuel est prévu pour la démonstration académique. La vérification automatique des citations contrôle la correspondance avec un extrait transmis et la fidélité de l’interprétation se vérifie à la lecture de la source.
