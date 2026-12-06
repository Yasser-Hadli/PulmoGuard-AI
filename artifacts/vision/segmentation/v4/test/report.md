# Évaluation U-Net V4 sur le test interne

Checkpoint époque 3, seuil 0.30, composantes de 128 pixels minimum sur une grille 384 × 384.
Le groupe des petits masques utilise la limite fixée en validation (772 pixels).

| Mesure | Validation au même réglage | Test |
|---|---:|---:|
| Dice positif | 0.344 | 0.361 |
| IoU positif | 0.235 | 0.252 |
| Dice petits masques | 0.221 | 0.227 |
| Nombre de petits masques | 119 | 124 |
| Positifs avec masque vide | 31 | 26 |
| Négatifs coloriés | 778 | 773 |
| Part des négatifs coloriés | 62.5% | 62.1% |

Erreur absolue moyenne de surface sur les positifs : 1.02 points de pourcentage.
Sur les petites zones : 0.77 points.
La surface est exprimée en pourcentage de la projection radiographique. Le calcul exclut le remplissage du redimensionnement.
Ce découpage est interne au corpus SIIM–ACR. Le même lot de radios a déjà servi à l’évaluation de classification.
