# Sprint 2 — PulmoGuard AI

## Objectif et périmètre

Préparer les données des futurs modèles sans entraîner de modèle. Les radiographies et les partitions du Sprint 1 sont utilisées en lecture seule. Les sorties sont dans `Dataset/processed/`, ignoré par Git.

## Yasser — prétraitement

`preprocessing.py` indexe les DICOM par nom de fichier, contrôle les doublons, lit les pixels et vérifie leur type et leurs dimensions. Les images monochromes 2D sont acceptées. Les transformations DICOM de modalité (LUT ou pente/interception), puis VOI (LUT ou fenêtre si présente), sont appliquées avant la normalisation min–max de chaque image en flottants entre 0 et 1. Une image constante devient nulle. MONOCHROME1 est inversé après normalisation pour placer les intensités dans le même sens de présentation que MONOCHROME2. La normalisation par image modifie l'échelle absolue et ne constitue pas une calibration physique. Les autres interprétations, images multicanaux et valeurs non finies sont rejetées.

Le redimensionnement bilinéaire conserve le rapport d'aspect ; un padding noir centré complète la taille choisie. Les dimensions d'origine sont retournées. La gestion du padding DICOM et la qualité visuelle sur l'ensemble de la population doivent être étudiées avant usage clinique.

## Anas — segmentation

`segmentation_dataset.py` charge les annotations et partitions sans les modifier, détecte les doublons, fuites et étiquettes incohérentes et réutilise `fusionner` et le décodeur SIIM validés du Sprint 1. Chaque accès charge une seule image et son masque, fusionné par OU. Le masque suit la même géométrie que l'image avec interpolation au plus proche voisin. Les tableaux retournés ont la forme `(1, hauteur, largeur)` pour un futur U-Net ; les images sont float32 et les masques uint8 binaires. Les exemples positifs, négatifs et multi-annotations sont enregistrés localement par `validate_sprint2.py`. Une vérification par un spécialiste reste nécessaire : la cohérence technique ne prouve pas la validité médicale des masques.

## Mohammed — régression

`regression_targets.py` lit les dimensions originales dans chaque en-tête DICOM, reconstruit le masque à cette résolution et calcule `100 * pixels du masque / pixels totaux`. L'union évite le double comptage des régions chevauchantes. Les trois CSV, statistiques JSON et histogramme sont générés localement. La couverture des annotations, l'absence de fuite et la cohérence des étiquettes sont vérifiées. Ce pourcentage représente une aire de pixels sur l'image 2D entière, pas un volume d'air ni une proportion anatomique du poumon.

## Tests et limites

La suite `python -m unittest -v test_sprint2 test_verification_masques` a réussi : neuf tests, dont les quatre tests RLE du Sprint 1. Elle couvre une image DICOM synthétique MONOCHROME1 avec transformation de modalité, les images constantes et non finies, la géométrie, la binarité, les annotations chevauchantes et la fuite entre partitions. Le contrôle d'intégration lit trois images réelles et compare les cibles aux masques d'origine. Les fichiers `regression_stats.json` et les graphiques détaillent les résultats lorsque le traitement complet réussit. Aucune assertion de validation clinique n'est faite.

## Reproduction sous CMD (Python 3.11)

```cmd
py -3.11 -m pip install -r requirements.txt
py -3.11 -m unittest -v test_sprint2 test_verification_masques
py -3.11 regression_targets.py
py -3.11 validate_sprint2.py
```

Si le lanceur `py` ne voit pas Python 3.11, utiliser le chemin complet vers son exécutable. Prévoir un temps de lecture des 10 675 en-têtes DICOM. Ne pas exécuter `split_dataset.py` pour reproduire le sprint : il réécrit les partitions.

## Résultats de cette exécution et état du sprint

- Branche : `dev` ; aucun fichier ajouté à l'index Git.
- Neuf tests réussis, zéro échec, dont les quatre tests RLE historiques.
- Une radiographie réelle a été lue : dimensions initiales 1 024 × 1 024, sortie 256 × 256, minimum 0,02044, maximum 0,99623 et moyenne 0,68964 après redimensionnement.
- Le calcul complet a réussi : 7 472 images train, 1 601 validation et 1 602 test, soit 10 675 images, dont 2 379 positives, 8 296 négatives et 624 à annotations positives multiples. Les 8 296 surfaces nulles correspondent aux négatifs.
- La surface minimale est 0 %, la maximale 15,3943 %, la moyenne des positifs 1,3680 % et leur médiane 0,8100 %. Les quartiles des positifs sont 0,3808 % et 1,7553 %.
- Les trois CSV, `regression_stats.json`, `surfaces_positives.png` et trois visualisations ont été produits dans `Dataset/processed/`. La validation intégrée a réussi pour les exemples négatif, positif et multi-annotations. Les dimensions de ces exemples sont 1 024 × 1 024 ; leurs nombres de pixels annotés sont respectivement 0, 52 926 et 45 542.
- Un contrôle d'intégration s'arrêtait après avoir trouvé les trois catégories ; il a été corrigé pour vérifier les fichiers de cibles des trois partitions. Un affichage de progression a été ajouté au calcul des cibles pour faciliter le suivi des prochaines exécutions.
- Le calcul d'une exécution antérieure avait été interrompu après une longue attente ; cette exécution complète a réussi. La cohérence technique ne constitue pas une validation médicale : l'alignement anatomique des masques doit être examiné par un spécialiste. La lecture des pixels et la qualité visuelle n'ont été contrôlées que sur des exemples, pas sur les 10 675 images.
