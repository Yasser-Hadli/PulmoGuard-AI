# Sprint 3 — PulmoGuard AI : état et résultats

## Objectif et prérequis

Contrôler les partitions, préparer le chargement des trois tâches et analyser les données sans entraîner de modèle. Les modules du Sprint 2, ses cibles locales et ses neuf tests ont été contrôlés : les tests et la validation intégrée sur trois exemples réels réussissent. La lecture de tous les pixels et la validation médicale des masques ne sont pas établies.

## Yasser — partitions

`validate_splits.py` vérifie les colonnes, doublons, fuites, étiquettes, annotations, présence des fichiers et cohérence numérique des cibles. Il compare en mémoire le résultat de la méthode de `split_dataset.py`, graine 42, aux partitions sans les réécrire. L'audit de leurs en-têtes ne sauvegarde aucune valeur d'identifiant patient ou étude.

| Partition | Images | Positives | Négatives | Positives (%) | Écart global (points) |
|---|---:|---:|---:|---:|---:|
| Train | 7 472 | 1 665 | 5 807 | 22,283 | -0,0025 |
| Validation | 1 601 | 357 | 1 244 | 22,299 | +0,0128 |
| Test | 1 602 | 357 | 1 245 | 22,285 | -0,0011 |

Les 10 675 annotations sont couvertes ; 37 DICOM non annotés sont exclus. Les trois ensembles sont reproduits exactement. Les 10 675 en-têtes ont été lus sans erreur et indiquent tous 1 024 × 1 024 pixels. Les identifiants PatientID et StudyInstanceUID observés sont chacun distincts, présents et sans chevauchement entre partitions. Si ces valeurs sont anonymisées par image, cela ne démontre pas l'indépendance des patients réels. La stratification maintient des proportions de classes voisines entre ensembles.

## Anas — DataLoaders

`ml_dataloaders.py`, `visualize_dataloaders.py` et `validate_sprint3.py` ont été exécutés après installation autorisée de PyTorch 2.15.0+cpu. Cinq tests synthétiques réussissent. L'intégration a chargé un batch réel de deux images pour chaque tâche et vérifié les identifiants, images, labels, masques et surfaces ; les trois batches sont cohérents. Les visualisations des batches et de l'augmentation ont été produites localement. Le premier exemple d'augmentation étant négatif, la sélection a été corrigée pour montrer un masque positif.

Le format prévu est un dictionnaire contenant `ImageId`, `image` float32 `[B,1,H,W]`, `target` float32 (scalaire par image pour classification/régression, `[B,1,H,W]` pour segmentation), et `original_shape` `[B,2]`. Le chargement s'appuie sur les modules du Sprint 2, à la demande, avec `num_workers=0` par défaut. Une augmentation d'intensité modérée est prévue uniquement pour train ; aucune transformation géométrique n'est appliquée, donc la position du masque ne change pas. Les champs de régression expriment des pourcentages, et non des probabilités.

Exemple d'utilisation :

```python
from ml_dataloaders import make_loader
loader = make_loader('train', 'segmentation', batch_size=2, size=256, seed=42, augment=True)
batch = next(iter(loader))
```

## Mohammed — statistiques

`dataset_statistics.py` vérifie les cibles et produit tableaux et graphiques locaux. Les 2 379 positives représentent 22,286 % des images ; le ratio négatives/positives est 3,487. Les 8 296 négatives ont une surface nulle. La surface maximale est 15,3943 %. Pour les positives, la moyenne est 1,3680 %, la médiane 0,8100 %, l'écart-type de population 1,5889 %, et les premier et troisième quartiles 0,3808 % et 1,7553 %. La surface mesure la proportion de pixels annotés de l'image d'origine, sans interprétation clinique de volume ou gravité.

Le déséquilibre peut favoriser une prédiction négative majoritaire. Pour un futur sprint, envisager une pondération des classes, un échantillonnage pondéré sur train, une perte adaptée et une augmentation prudente. Comparer rappel, F1, spécificité et ROC-AUC sur validation ; ne pas rééquilibrer validation et test, et ne pas choisir de stratégie sur le test final.

## Vérifications et limites

Python 3.11.0 ; NumPy, Pandas, PyDICOM, Pillow, Matplotlib, scikit-learn et PyTorch 2.15.0+cpu sont présents. L'installation de PyTorch a également mis à jour setuptools de 65.5.0 à 78.1.0. Aucun paquet CUDA ni pilote n'a été installé. `requirements.txt` précise la distribution CPU vérifiée. Les 24 tests réussissent, dont cinq tests PyTorch et les neuf tests antérieurs. Les en-têtes ont été lus, mais les pixels de toutes les images n'ont pas été décodés : des images illisibles restent possibles. Les annotations multiples ont été fusionnées et contrôlées lors du calcul complet du Sprint 2, sans validation anatomique spécialisée.

Les sorties locales sont dans `Dataset/processed/`, ignoré par Git. La lecture des images est progressive. Les fichiers préexistants non suivis proviennent du Sprint 2 et ont été conservés.

## Commandes CMD

```cmd
py -3.11 -m unittest -v test_verification_masques test_sprint2 test_validate_splits test_dataset_statistics
py -3.11 validate_splits.py
py -3.11 dataset_statistics.py
py -3.11 -m unittest -v test_ml_dataloaders
py -3.11 visualize_dataloaders.py
py -3.11 validate_sprint3.py
```

## Questions pour l'encadrement

1. **Pourquoi une stratification ?** Pour garder des proportions de classes proches dans les trois ensembles.
2. **Pourquoi ne pas refaire les partitions ?** Pour préserver l'évaluation déjà définie et comparable.
3. **Comment détecter une fuite d'image ?** Par l'intersection des ensembles d'ImageId.
4. **Pourquoi cela ne garantit-il pas l'indépendance des patients ?** Les identifiants peuvent être anonymisés différemment pour chaque image.
5. **Pourquoi garder le test final à part ?** Pour évaluer une configuration choisie sans utiliser ses résultats pour l'ajuster.
6. **Pourquoi charger à la demande ?** Pour éviter de conserver toutes les radiographies en mémoire.
7. **Pourquoi un masque binaire ?** Il identifie les pixels annotés de référence pour la segmentation.
8. **Pourquoi le plus proche voisin pour les masques ?** Il évite de créer des valeurs intermédiaires entre 0 et 1.
9. **Pourquoi une augmentation modérée ?** Pour réduire le risque de produire des images anatomiquement trompeuses.
10. **Pourquoi fusionner les annotations ?** Pour représenter l'union des régions sans double comptage.
11. **Que signifie la cible de régression ?** Le pourcentage de pixels annotés sur l'image 2D originale.
12. **Pourquoi ne pas se limiter à l'accuracy ?** Avec des classes déséquilibrées, prédire majoritairement la classe négative peut sembler performant tout en manquant des cas positifs.
13. **Qu'apporte le rappel ?** Il mesure la part des positifs correctement détectés.
14. **Les contrôles techniques valident-ils les masques médicalement ?** Non, un examen spécialisé est nécessaire.

**Statut : Sprint 3 terminé avec réserves** : les contrôles et batches prévus ont réussi, mais l'indépendance des patients réels, la lisibilité de tous les pixels et la validité anatomique des masques ne sont pas démontrées.

## Environnement virtuel du projet

Un environnement isolé `.venv` a ensuite été créé avec Python 3.11 et les dépendances de `requirements.txt`, dont PyTorch 2.15.0+cpu. Dans cet environnement, un calcul CPU et `pip check` réussissent ; `torch.version.cuda` vaut `None`. Les 24 tests et `validate_sprint3.py` ont été exécutés à nouveau avec succès : trois batches réels de classification, segmentation et régression sont cohérents. L'installation antérieure de PyTorch dans le Python global, effectuée avec autorisation avant la création de `.venv`, n'a pas été retirée.

Sous CMD, depuis la racine du projet :

```cmd
.venv\Scripts\python.exe -m unittest -v test_verification_masques test_sprint2 test_validate_splits test_dataset_statistics test_ml_dataloaders
.venv\Scripts\python.exe validate_sprint3.py
```

La RTX 4060 et une éventuelle installation CUDA seront étudiées séparément au Sprint 4 ; aucun entraînement n'a été lancé.
