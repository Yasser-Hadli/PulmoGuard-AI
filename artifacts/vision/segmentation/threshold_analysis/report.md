# U-Net · analyse des seuils sur la validation

Sept seuils et quatre tailles minimales ont été testés par modèle, sur une grille commune de 384 × 384.
Les composantes utilisent une connectivité à huit voisins. Les références au seuil 0,50 ont été vérifiées.

| Réglage | Modèle | Seuil | Min. pixels | Dice positif | Dice petits masques | Négatifs coloriés | Pixels coloriés par négatif (moy.) |
|---|---|---:|---:|---:|---:|---:|---:|
| Référence | V1 | 0.50 | 0 | 0.2923 | 0.2761 | 1135 | 821.4 |
| Référence | V2 | 0.50 | 0 | 0.2694 | 0.2058 | 1192 | 1383.9 |
| Dice maximal | V1 | 0.30 | 0 | 0.2986 | 0.2666 | 1157 | 1030.0 |
| Compromis | V1 | 0.60 | 64 | 0.2855 | 0.2790 | 1044 | 703.4 |

Pour le compromis, le Dice sur les petits masques doit rester au moins à 0.2761 (référence V1). Parmi ces réglages, celui avec le moins de négatifs coloriés est retenu, puis le Dice positif le plus élevé départage les égalités.

Les seuils sont explorés et comparés sur la validation. Ces mesures servent à choisir les prochains essais. Elles ne constituent pas une mesure indépendante sur le test.

## Décision

V1 reste le point de départ. Son meilleur Dice positif observé est de 0,2986 contre 0,2712 pour V2. Le compromis retire 91 radios négatives de la liste des radios coloriées, avec une baisse du Dice positif de 0,2923 à 0,2855. Sur la figure, le filtre élimine une petite zone parasite, tandis que les grands faux masques persistent. Avec 1 044 radios négatives sur 1 244 encore coloriées, la prochaine expérience doit améliorer l'apprentissage de la segmentation. L'estimation de surface à partir de ces masques est à reporter.
