# U-Net · analyse des seuils sur la validation

Sept seuils et quatre tailles minimales ont été testés par modèle, sur une grille commune de 384 × 384.
Les composantes utilisent une connectivité à huit voisins. Les références au seuil 0,50 ont été vérifiées.

| Réglage | Modèle | Seuil | Min. pixels | Dice positif | Dice petits masques | Négatifs coloriés | Pixels coloriés par négatif (moy.) |
|---|---|---:|---:|---:|---:|---:|---:|
| Référence | V1 | 0.50 | 0 | 0.2923 | 0.2761 | 1135 | 821.4 |
| Référence | V4 | 0.50 | 0 | 0.3370 | 0.2247 | 827 | 529.2 |
| Dice maximal | V4 | 0.30 | 0 | 0.3491 | 0.2298 | 911 | 701.5 |
| Compromis | V1 | 0.60 | 64 | 0.2855 | 0.2790 | 1044 | 703.4 |

Pour le compromis, le Dice sur les petits masques doit rester au moins à 0.2761 (référence V1). Parmi ces réglages, celui avec le moins de négatifs coloriés est retenu, puis le Dice positif le plus élevé départage les égalités.

Les seuils sont explorés et comparés sur la validation. Ces mesures servent à choisir les prochains essais. Elles ne constituent pas une mesure indépendante sur le test.
