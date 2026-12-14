# Rapport d’intégration PulmoGuard AI

## État initial et branches

Le 14 décembre 2026, `integration/full-project` pointait sur `547624a`, fusion de `dev` et `SAIF-RAG`. La fusion de `origin/anas/segmentation-unet` (`21ee3a2`) était en cours, ses conflits résolus et indexés. Une modification préexistante non indexée remplaçait les dépendances racine par `-r vision/requirements.txt`. La branche `dev` était à `38c704f` et `main` à `60fceb8`. La sauvegarde `backup/dev-before-integration` est conservée.

La fusion Anas a été terminée par `ac4c38b`. Les implémentations U-Net de Saif (`unet.py`, `train_segmentation.py`) et d’Anas (`unet_anas.py`, `train_segmentation_anas.py`) restent distinctes. Les résolutions préexistantes conservent leurs constructeurs respectifs ; la documentation et la configuration Anas sont conservées. Les historiques de SAIF, SAIF-RAG et Anas sont inclus dans cette fusion.

## Modifications et dépendances

- Le `requirements.txt` racine utilise la modification préexistante pointant vers les dépendances Vision ; les anciennes dépendances nécessaires restent dans `vision/requirements-core.txt`. Les fichiers Vision et RAG demandent tous deux torch 2.8.0 et torchvision 0.23.0.
- `.dockerignore` exclut les environnements `.venv-*`, les fichiers `.env`, les DICOM, le dataset et les partitions locaux du contexte Docker.
- `pytest.ini` évite la collecte dans les datasets, modèles, données et artefacts locaux tout en conservant les tests à la racine et dans `tests`.
- L’environnement isolé `.venv-integration` existait déjà et a été réutilisé : Python 3.11.0, torch 2.8.0+cpu, torchvision 0.23.0+cpu, pytest 9.2.0. `pip check` : aucune dépendance cassée.

## Vérifications

- `compileall -q src tests` et imports des cinq symboles de segmentation : réussis.
- `tests/vision/test_segmentation.py` : 12 réussis ; `tests/vision` : 38 réussis ; `tests/rag` : 3 réussis.
- `pytest -q` : 65 réussis et 7 sous-tests réussis, aucun échec ni test ignoré signalé. La première collecte complète, qui parcourait les données locales, a été interrompue puis relancée après configuration de la collecte.
- Inférence synthétique CPU sur `UNet`, `ResNetUNet` et `PneumothoraxUNet` : sortie `(1, 1, 64, 64)` pour chacune. Imports de l’API RAG, des deux pipelines de segmentation et du module de démonstration Vision : réussis.
- Les tests existants couvrent notamment prétraitement, RLE, partitions et DataLoaders sur données synthétiques. Aucun entraînement complet n’a été lancé ; les services externes, l’interface interactive et les résultats sur le dataset complet n’ont pas été validés de bout en bout.

## Git LFS et checkpoints

Les dix checkpoints suivis par LFS sont présents : quatre de classification, quatre de segmentation et deux de régression. `git lfs pull` et `git lfs fsck` ont réussi. Chacun a été chargé sur CPU avec `weights_only=True` et ses paramètres ont été acceptés par l’architecture correspondante avec chargement strict. Aucun poids n’a été remplacé ni réentraîné.

## Docker et ressources externes

`docker compose config --quiet` échoue directement car `.env` est absent. Une copie temporaire de la configuration remplaçant sa référence par `.env.example` a validé la configuration normale et le profil `training`. Aucun `.env` local n’a été créé ou remplacé. Les images n’ont pas été construites et les services n’ont pas été démarrés ; les connexions à Qdrant, Ollama, aux modèles externes et au dataset restent à vérifier dans l’environnement de déploiement. Sous Windows, renseigner les chemins de montage du dataset dans `.env`.

## Sécurité

Les noms des objets Git historiques ont été recherchés pour les DICOM, `.env`, environnements virtuels et archives ; aucun correspondant trouvé. Une recherche de motifs usuels de secrets dans 255 blobs texte historiques n’a rien signalé ; aucun blob Git ne dépasse 10 Mo. Les notebooks suivis ne contiennent aucune sortie enregistrée. Les protections `.gitignore` et `.dockerignore` ont été examinées. Ces recherches automatiques ne prouvent pas l’absence de toute donnée sensible ni ne vérifient les droits de redistribution des documents tiers présents dans `data/rag`.

## Publication et points restants

Les services nécessitent leur configuration et leurs ressources externes. Les chemins de sortie des nouveaux modèles Anas sont distincts des checkpoints V1–V4 existants. Les checkpoints des deux familles de segmentation ont des architectures et formats propres : utiliser le pipeline correspondant.

Après validation, `dev` puis `main` ont été avancées par fast-forward et publiées au commit `cbfa2b7` (« Harden integration environment and document validation »). À cette étape, `dev`, `main`, `origin/dev` et `origin/main` pointaient toutes sur ce commit. Après `git fetch origin`, les vérifications `git merge-base --is-ancestor` de `origin/SAIF`, `origin/SAIF-RAG`, `origin/anas/segmentation-unet` et `origin/dev` dans `origin/main` ont toutes renvoyé 0. La suite complète a été relancée sur `dev` : 65 tests et 7 sous-tests réussis. Un commit documentaire ultérieur consigne ces résultats.
