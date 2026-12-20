# PulmoGuard AI — Rapport V7 / V8 / V9 : effet du dataset augmenté

*20 décembre 2026 · branche `anas/segmentation-v7` · sections 1 à 6 : **validation** (1 601 radios, 357 malades) · section 7 : **test final** (1 602 radios, 357 malades), évalué une seule fois avec des réglages figés sur la validation.*

## Résultat final (test)

| Tâche | Référence | **Modèle retenu** | Gain sur le test | Certain ? |
|---|---|---|---|---|
| Classification | V3B : ROC-AUC 0,901 | **V8 : 0,917** (combinaison V3B+V7b+V8 : 0,923) | +0,016 (combinaison : +0,022) | ✅ IC 95 % [+0,002 ; +0,029] (combinaison : [+0,015 ; +0,030]) |
| Segmentation | V4 : Dice 0,361 · 25 malades oubliés · 773 fausses alertes | **V8 (97 %) + V9 : Dice 0,464 · 24 oubliés · 413 fausses alertes** | Dice +0,104 · **fausses alertes -47 %** · oubliés -1 | ✅ IC 95 % [+0,081 ; +0,127] |
| Régression | V2 : erreur 0,468 pt | **V7b_ft : 0,432 pt** (V7a_ft : 0,433) | -0,036 pt | ✅ IC 95 % [-0,062 ; -0,012] |

Le détail est dans la **section 7**. Les sections suivantes décrivent la démarche, sur la validation.

## En bref (validation)

| Tâche | Modèle de référence | **Meilleur nouveau modèle** | Gain | Certain ? |
|---|---|---|---|---|
| Classification | V3B : ROC-AUC 0,910 | **V8 : 0,925** (V7b : 0,928) | +0,015 | ✅ IC 95 % [+0,002 ; +0,027] |
| Segmentation | V4 : Dice 0,344 | **V7a2 : Dice 0,456** | +0,112 | ✅ IC 95 % [+0,090 ; +0,133] |
| Régression | V2 : erreur 0,451 pt | **V7b_ft : 0,419 pt** (V7a_ft : 0,420) | -0,032 pt | ✅ IC 95 % [-0,057 ; -0,008] |

**Le dataset augmenté améliore les trois tâches**, et chaque gain est confirmé par un bootstrap apparié (2 000 tirages sur les mêmes radios).

## 1. Le dataset

- Seul le **train** est augmenté : 7 472 radios (1 665 malades). La validation et le test sont intacts.
- Chaque copie reçoit, en une fois : rotation ±7°, zoom 0,90–1,10, translation ±5 % (radio **et** masque, mêmes valeurs), luminosité et contraste ±15 % (radio seule). Pas de CLAHE. Une copie est retirée si plus de 2 % du masque sort de l'image.
- Une seule génération (34 883 PNG, 13 Go), deux listes :

| Liste | Malades | Saines | Total | % malades |
|---|---:|---:|---:|---:|
| V7a : original + 3 copies | 6 660 | 23 228 | 29 888 | 22 % |
| V7b : + 3 copies de plus pour les malades | 11 655 | 23 228 | 34 883 | 33 % |

## 2. Classification (ResNet18, 384 × 384)

| Modèle | Dataset | Réglages | ROC-AUC | PR-AUC | Perte* | Fausses alertes à 85 % / 90 % de sensibilité | Seuil F1 |
|---|---|---|---:|---:|---:|---:|---:|
| V3B (réf.) | train original | — | 0,910 | 0,736 | 0,552 | 175 / 283 | 0,68 |
| V7a | V7a | dropout 0,2, lr 1e-4 | 0,918 | 0,773 | 0,513 | 172 / 260 | 0,19 |
| V7b | V7b | idem | **0,928** | 0,788 | 0,689 | **167** / 235 | 0,12 |
| **V8** | V7b | dropout 0,5, wd 0,01, lr 3e-5, label smoothing 0,05 | 0,925 | **0,803** | **0,308** | 168 / **225** | **0,30** |
| Combinaison V3B + V7b + V8 | — | moyenne des probabilités | **0,931** | **0,805** | 0,308 | **148 / 215** | — |

\* perte sans pondération sur la validation (log loss), comparable entre modèles.

**Bootstrap (ROC-AUC) :** V7b – V3B = +0,018 [+0,008 ; +0,030] ✅ · V8 – V3B = +0,015 [+0,002 ; +0,027] ✅ · V8 – V7b = -0,003 [-0,013 ; +0,006] (équivalents) · V7a – V3B = +0,009 [-0,004 ; +0,021] (non certain).

**Le surapprentissage :**
- V7a et V7b apprennent le train par cœur : la perte du train tombe à ≈ 0, et la perte de validation monte de 0,73 à 1,75 (V7a) et de 0,71 à 1,22 (V7b). Leurs probabilités sont trop sûres d'elles, d'où les seuils très bas (0,19 et 0,12).
- **V8 corrige ce problème :** sa perte de validation **baisse** pendant les 20 époques (de 0,47 à 0,42), son seuil redevient normal (0,30), et sa ROC-AUC égale celle de V7b.

**Critères fixés pour V8 :** ROC-AUC ≥ 0,925 ✅ (0,9250) · perte < 0,689 ✅ (0,308) · fausses alertes à 85 % ≤ 167 ❌ de justesse (168).

👉 **Modèle recommandé : V8** (classement équivalent à V7b, probabilités fiables, le moins de fausses alertes à 90 % de sensibilité). **Meilleur résultat global : la combinaison V3B + V7b + V8.**

## 3. Segmentation (U-Net ResNet18, entraînement en 256, évaluation en 384, seuil 0,30, zones ≥ 128 px)

| Modèle | Dataset | lr | Époque | Dice malades | Dice petites zones | Malades sans masque | Saines avec fausse zone |
|---|---|---:|---:|---:|---:|---:|---:|
| V4 (réf.) | train original | 3e-4 | 3 | 0,344 | 0,221 | 31 | 778 (62,5 %) |
| V7a | V7a | 3e-4 | 1 | 0,360 | 0,241 | 19 | 924 (74,3 %) |
| V7b | V7b | 1e-4 | 1 | 0,410 | 0,255 | **13** | 665 (53,5 %) |
| **V7a2** | V7a | 1e-4 | 2 | **0,456** | **0,387** | 18 | **573 (46,1 %)** |

**Bootstrap (Dice malades) :** V7a2 – V4 = +0,112 [+0,090 ; +0,133] ✅ · V7b – V4 = +0,067 [+0,043 ; +0,089] ✅ · V7a2 – V7b = +0,045 [+0,022 ; +0,068] ✅.

**Critères (Dice ≥ V4 + 0,02 et pas plus de fausses alertes que V4) :** V7a2 ✅ · V7b ✅ · V7a ❌.

**⚠️ Problème important : les trois entraînements se sont effondrés.** Après 1 à 2 époques, le modèle ne dessine plus aucune zone, même sur le train (scores ≈ 0) :

| Modèle | Époque 1 | Époque 2 | Époque 3 |
|---|---:|---:|---:|
| V7a (lr 3e-4) | Dice 0,358 | **0** | 0 |
| V7b (lr 1e-4) | 0,415 | 0,381 | **0** |
| V7a2 (lr 1e-4) | 0,335 | 0,452 | **0,009** |

- Les meilleurs modèles ont été sauvegardés **avant** l'effondrement, et les entraînements effondrés ont été arrêtés à la main.
- Baisser le learning rate a retardé l'effondrement sans l'empêcher.
- **Cause probable :** la perte BCE + Dice est calculée image par image. Sur les 78 % de radios saines, « ne rien dessiner » donne une perte nulle, et cette pression finit par emporter le modèle. Une époque de V7 fait 4 fois plus de mises à jour qu'une époque de V4, donc l'effondrement arrive plus vite. La perte de validation **baisse** au moment de l'effondrement (de 0,93 à 0,41), ce qui confirme qu'elle est dominée par les radios saines.
- **Pistes de correction :** calculer le Dice uniquement sur les radios malades ou sur le lot entier, ajouter un planificateur du learning rate, ou évaluer plus souvent qu'une fois par époque.

👉 **Modèle recommandé : V7a2 (époque 2).** Le résultat est très bon, mais il vient d'un entraînement instable : à corriger avant d'aller plus loin.

## 4. Régression de la surface (ResNet18 à partir de V3B, en 2 phases comme V1 → V2)

Erreur absolue moyenne, en points de pourcentage de la surface de l'image :

| Modèle | Phase | Époque | **Erreur équilibrée** | Malades | Saines | Petites zones | Biais malades |
|---|---|---:|---:|---:|---:|---:|---:|
| V1 (réf.) | 1 | 1 | 0,559 | 1,047 | 0,071 | 0,296 | -0,89 |
| V2 (réf.) | 2 | 3 | 0,451 | 0,808 | 0,094 | 0,312 | -0,60 |
| V7a | 1 | 6 | 0,535 | 0,974 | 0,095 | 0,351 | -0,75 |
| **V7a_ft** | 2 | 9 | 0,420 | 0,769 | **0,071** | **0,277** | -0,53 |
| V7b | 1 | 5 | 0,537 | 0,976 | 0,098 | 0,334 | -0,77 |
| **V7b_ft** | 2 | 4 | **0,419** | **0,734** | 0,104 | 0,347 | **-0,39** |

**Bootstrap (gain d'erreur par rapport à V2) :** V7a_ft +0,031 [+0,009 ; +0,053] ✅ · V7b_ft +0,032 [+0,008 ; +0,057] ✅.

👉 **V7a_ft et V7b_ft sont équivalents.** V7b_ft est un peu meilleur sur les malades, V7a_ft sur les saines et les petites zones. Selon la règle choisie (erreur équilibrée), le gagnant est **V7b_ft**.

## 5. Le déroulement de la nuit

| Heure | Événement |
|---|---|
| ~03:50 | La classification V8 s'arrête à l'époque 3 : `dataloaders.py` a été modifié pendant l'entraînement (erreur de ma part). Elle est reprise plus tard depuis sa sauvegarde, sans changer le résultat. |
| 03:50 | La segmentation V7a (lr 3e-4) s'effondre à l'époque 2 ; arrêt à 04:06. |
| 04:06 | La segmentation V7b (lr 1e-4) s'effondre à l'époque 3 ; arrêt à 04:21. |
| 04:21 → 06:22 | Régressions V7a, V7a_ft, V7b et V7b_ft, toutes sans erreur. |
| 06:22 → 07:27 | Reprise et fin de la classification V8 (20 époques). |
| 07:27 → 07:43 | Segmentation V7a2 (lr 1e-4) : meilleur modèle à l'époque 2, effondrement à l'époque 3, arrêt. |

## 6. Segmentation V9 : correction de l'effondrement, puis réglage des fausses alertes

**La correction (V9).** Même recette que V7a2 (dataset V7a, lr 1e-4), avec deux options ajoutées à `train_segmentation.py` (valeurs par défaut inchangées pour les anciens modèles) :
- `dice_on: positives` : le terme Dice ne compte que les radios malades du lot, et le BCE reste sur toutes les radios ;
- `evals_per_epoch: 2` : une validation au milieu et à la fin de chaque époque.

**Résultat :** **plus aucun effondrement** pendant 13 époques (arrêt automatique). Meilleur modèle à l'époque 7,5.

| Validation (seuil 0,30, 128 px) | Dice malades | Dice petites zones | Malades oubliés | Fausses alertes | Erreur de surface |
|---|---:|---:|---:|---:|---:|
| V4 | 0,344 | 0,221 | 31 | 778 | 0,96 pt |
| V7a2 | 0,456 | 0,387 | 18 | **573** | 0,73 pt |
| **V9** | **0,482** | **0,387** | **6** | 831 | **0,69 pt** |

V9 – V7a2 = +0,027 de Dice [+0,008 ; +0,045] ✅. Mais V9 fait **plus de fausses alertes** que V4.

**Les fausses alertes (validation).**
- **Le seuil et le filtre de taille ne suffisent pas.** Les fausses zones de V9 sont assez grandes : pour garder au plus 10 malades oubliés, on ne descend qu'à 760 fausses alertes au mieux (seuil 0,7, 128 px). Le tableau complet est dans `segmentation_sweep_val.json`.
- **Le filtre du classifieur V8, en revanche, fonctionne.** Quand V8 juge une radio clairement saine, on efface la zone dessinée par V9. Le seuil de V8 est réglé pour laisser passer 97 % ou 99 % des malades de la validation :

| Validation | Malades oubliés | Fausses alertes | Dice malades |
|---|---:|---:|---:|
| V9 seul | 6 | 831 | 0,482 |
| V8 (99 %) + V9 | 8 | 683 | 0,480 |
| **V8 (97 %) + V9** ⭐ | 15 | **446** | 0,476 |
| V8 (97 %) + V7a2 | 24 | 358 | 0,451 |

👉 **Choix fait avant le test : V8 (97 %) + V9** (le meilleur équilibre), avec V8 (99 %) + V9 comme alternative si la priorité absolue est de ne pas rater de malades.

## 7. Test final (1 602 radios, 357 malades, évaluation unique)

Tous les seuils viennent de la validation et n'ont pas été modifiés. Le contrôle de cohérence est bon : V4 retrouve son score de test officiel (Dice 0,361, 773 fausses alertes).

**Classification**

| Modèle | ROC-AUC | PR-AUC | Au seuil « 90 % » de la validation : sensibilité / fausses alertes / oubliés | Au seuil F1 : sensibilité / spécificité |
|---|---:|---:|---|---|
| V3B (réf.) | 0,901 | 0,729 | 88,0 % / 266 / 43 | 72,0 % / 89,0 % |
| V7b | 0,921 | 0,792 | 86,8 % / 207 / 47 | 69,5 % / 91,7 % |
| **V8** | 0,917 | 0,795 | 86,6 % / **198** / 48 | **73,1 %** / 91,6 % |
| Combinaison V3B+V7b+V8 | **0,923** | **0,796** | 86,3 % / **198** / 49 | — |

Bootstrap (ROC-AUC) : V8 – V3B +0,016 [+0,002 ; +0,029] ✅ · V7b – V3B +0,020 [+0,007 ; +0,033] ✅ · combinaison – V3B +0,022 [+0,015 ; +0,030] ✅ · V8 – V7b -0,005 [-0,016 ; +0,006] (équivalents).

⚠️ Sur le test, les sensibilités sont un peu plus basses qu'annoncé par la validation : le seuil « 90 % » donne 86 à 88 %. C'est l'optimisme attendu d'un seuil choisi sur la validation. Au même seuil, V8 fait **68 fausses alertes de moins** que V3B, pour 5 malades oubliés de plus.

**Segmentation (seuil 0,30, 128 px ; filtre V8 aux seuils de la validation : 0,0555 pour 97 % et 0,0389 pour 99 %)**

| Modèle | Dice malades | Malades oubliés | Fausses alertes | Erreur de surface |
|---|---:|---:|---:|---:|
| V4 (réf.) | 0,361 | 25 | 773 (62,1 %) | 1,02 pt |
| V7a2 | 0,450 | 15 | 556 (44,7 %) | 0,78 pt |
| V9 | **0,483** | **7** | 842 (67,6 %) | **0,66 pt** |
| **V8 (97 %) + V9** ⭐ | 0,464 | 24 | **413 (33,2 %)** | — |
| V8 (99 %) + V9 | 0,481 | 10 | 656 (52,7 %) | — |

Bootstrap (Dice par rapport à V4) : V9 +0,123 [+0,101 ; +0,145] ✅ · V8 (97 %) + V9 +0,104 [+0,081 ; +0,127] ✅ · V8 (99 %) + V9 +0,120 [+0,098 ; +0,143] ✅ · V7a2 +0,090 [+0,068 ; +0,111] ✅.

👉 **Le choix fait avant le test, V8 (97 %) + V9, est confirmé :** autant de malades détectés que V4 (24 oubliés contre 25), **47 % de fausses alertes en moins** (413 contre 773) et un Dice de +0,104. Si l'on préfère rater encore moins de malades, **V8 (99 %) + V9** n'en oublie que 10 sur 357, avec 15 % de fausses alertes en moins que V4.

**Régression**

| Modèle | Erreur équilibrée | Malades | Saines | Petites zones | Biais malades |
|---|---:|---:|---:|---:|---:|
| V2 (réf.) | 0,468 | 0,857 | 0,079 | **0,267** | -0,62 |
| V7a_ft | 0,433 | 0,812 | **0,054** | 0,279 | -0,58 |
| **V7b_ft** | **0,432** | **0,778** | 0,086 | 0,332 | **-0,45** |

Bootstrap (gain d'erreur par rapport à V2) : V7a_ft +0,035 [+0,015 ; +0,056] ✅ · V7b_ft +0,036 [+0,012 ; +0,062] ✅.

## 7 bis. Comparaison de toutes les versions (validation, même méthode pour toutes)

**Classification** (seuil choisi sur la validation pour maximiser le F1 ; « FA » = fausses alertes sur 1 244 radios saines)

| Version | Époque | ROC-AUC | PR-AUC | Perte | Seuil | Sensibilité | Spécificité | F1 | FA | Oubliés | FA à 85 % | FA à 90 % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| V1 | 11 | 0,905 | 0,738 | 0,589 | 0,46 | 80,1 % | 87,0 % | 0,711 | 162 | 71 | 217 | 322 |
| V2 | 6 | 0,904 | 0,717 | 0,487 | 0,78 | 75,4 % | 88,4 % | 0,699 | 144 | 88 | 227 | 291 |
| V3A | 6 | 0,908 | 0,748 | 0,471 | 0,18 | 78,7 % | 88,5 % | 0,720 | 143 | 76 | 221 | 282 |
| V3B | 8 | 0,910 | 0,736 | 0,552 | 0,68 | 83,2 % | 88,2 % | 0,742 | 147 | 60 | 175 | 283 |
| V4 | 3 | 0,889 | 0,719 | 0,364 | 0,30 | 70,9 % | 88,7 % | 0,675 | 140 | 104 | 278 | 390 |
| V5 | 1 | 0,895 | 0,717 | 0,346 | 0,31 | 71,7 % | 90,8 % | 0,704 | 114 | 101 | 236 | 333 |
| V7a | 5 | 0,918 | 0,773 | 0,513 | 0,19 | 80,1 % | 90,0 % | 0,746 | 124 | 71 | 172 | 260 |
| V7b | 10 | **0,928** | 0,788 | 0,689 | 0,12 | 78,2 % | **91,4 %** | 0,751 | **107** | 78 | **167** | 235 |
| **V8** | 16 | 0,925 | **0,803** | 0,308 | 0,30 | 82,6 % | 89,5 % | **0,754** | 130 | 62 | 168 | **225** |

**Segmentation** (seuil 0,30, composantes ≥ 128 px, grille 384, pour toutes les versions ; « FA » = radios saines avec une zone dessinée, sur 1 244)

| Version | Époque | Dice malades | IoU malades | Dice petites zones | Malades oubliés | FA | Erreur de surface |
|---|---:|---:|---:|---:|---:|---:|---:|
| V1 | 5 | 0,298 | 0,194 | 0,268 | 15 | 1 082 | 1,05 pt |
| V2 | 6 | 0,271 | 0,172 | 0,196 | 7 | 1 134 | 1,37 pt |
| V3 | 5 | 0,266 | 0,172 | 0,243 | 29 | 996 | 1,04 pt |
| V4 | 3 | 0,344 | 0,235 | 0,221 | 31 | 778 | 0,96 pt |
| V5 | 2 | 0,180 | 0,128 | 0,073 | 181 | **346** | 1,14 pt |
| V6 | 3 | 0,254 | 0,172 | 0,189 | 106 | 402 | 1,07 pt |
| V7a | 1 | 0,360 | 0,251 | 0,241 | 19 | 924 | 0,98 pt |
| V7a2 | 2 | 0,456 | 0,333 | **0,387** | 18 | 573 | 0,73 pt |
| V7b | 1 | 0,410 | 0,294 | 0,255 | 13 | 665 | 1,17 pt |
| **V9** | 7,5 | **0,482** | **0,357** | **0,387** | **6** | 831 | **0,69 pt** |
| **V8 (97 %) + V9** | — | 0,476 | — | — | 15 | 446 | — |

**Régression** (erreur moyenne en points de % de la surface)

| Version | Phase | Époque | Erreur équilibrée | Malades | Saines | Petites zones | Biais malades |
|---|---|---:|---:|---:|---:|---:|---:|
| V1 | 1 | 1 | 0,559 | 1,047 | 0,071 | 0,296 | -0,89 |
| V2 | 2 | 3 | 0,451 | 0,808 | 0,094 | 0,312 | -0,60 |
| V7a | 1 | 6 | 0,535 | 0,974 | 0,095 | 0,351 | -0,75 |
| V7a_ft | 2 | 9 | 0,420 | 0,769 | **0,071** | **0,277** | -0,53 |
| V7b | 1 | 5 | 0,537 | 0,976 | 0,098 | 0,334 | -0,77 |
| **V7b_ft** | 2 | 4 | **0,419** | **0,734** | 0,104 | 0,347 | **-0,39** |

## 8. Limites

- Une seule graine (42) par expérience : la variabilité d'un entraînement à l'autre n'est pas mesurée.
- Le découpage est interne au corpus SIIM-ACR : il n'y a pas de validation externe (autre hôpital).
- Même avec le meilleur réglage, la segmentation dessine encore une zone sur un tiers des radios saines.
- Les probabilités de V7a et V7b sont mal calibrées. V8 corrige en grande partie ce problème.

## 9. Prochaines étapes proposées

1. **Commit** sur `anas/segmentation-v7` (code, configs, tests, rapport), avec votre accord.
2. **Intégrer la combinaison V8 + V9 dans la démo Streamlit**, avec votre accord.
3. Pistes d'amélioration : un planificateur du learning rate pour la segmentation, la résolution 384, et plusieurs graines pour mesurer la stabilité.

## Fichiers

- Meilleurs modèles : `artifacts/vision/v7_report/best_models.json`
- Chiffres détaillés : `classification_val.json`, `segmentation_val.json` et `regression_val.json` (même dossier)
- Courbes de classification : `artifacts/vision/classification/{v7a,v7b,v8}/training_curves.png`
- Configs : `configs/classification_v7a|v7b|v8.yaml`, `segmentation_v7a|v7a2|v7b.yaml`, `regression_v7a|v7a_ft|v7b|v7b_ft.yaml`
