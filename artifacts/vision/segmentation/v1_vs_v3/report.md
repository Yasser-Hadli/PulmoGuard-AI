# U-Net · analyse des seuils sur la validation

Sept seuils et quatre tailles minimales ont été testés par modèle, sur une grille commune de 384 × 384.
Les composantes utilisent une connectivité à huit voisins. Les références au seuil 0,50 ont été vérifiées.

| Réglage | Modèle | Seuil | Min. pixels | Dice positif | Dice petits masques | Négatifs coloriés | Pixels coloriés par négatif (moy.) |
|---|---|---:|---:|---:|---:|---:|---:|
| Référence | V1 | 0.50 | 0 | 0.2923 | 0.2761 | 1135 | 821.4 |
| Référence | V3 | 0.50 | 0 | 0.2553 | 0.2485 | 1082 | 563.9 |
| Dice maximal | V1 | 0.30 | 0 | 0.2986 | 0.2666 | 1157 | 1030.0 |
| Compromis | V1 | 0.60 | 64 | 0.2855 | 0.2790 | 1044 | 703.4 |

Pour le compromis, le Dice sur les petits masques doit rester au moins à 0.2761 (référence V1). Parmi ces réglages, celui avec le moins de négatifs coloriés est retenu, puis le Dice positif le plus élevé départage les égalités.

Les seuils sont explorés et comparés sur la validation. Ces mesures servent à choisir les prochains essais. Elles ne constituent pas une mesure indépendante sur le test.

## Lecture des résultats

- Au seuil commun de 0,50, V3 réduit le nombre de radios négatives coloriées de 1 135 à 1 082 et la surface moyenne coloriée sur les négatifs d'environ 31 %. Le Dice positif recule de 0,2923 à 0,2553.
- Avec le même plafond de 1 044 radios négatives coloriées, le meilleur Dice positif de V1 est de 0,2901 (seuil 0,50, filtre 128 px, 1 026 négatifs coloriés) contre 0,2655 pour V3 (seuil 0,30, filtre 128 px, 996 négatifs coloriés).
- Le meilleur Dice sur les petits masques de V3 est de 0,2505 sur les réglages essayés. Il reste inférieur à la référence V1 de 0,2761.

V1 reste le modèle retenu. V3 Tversky prédit des zones plus conservatrices, mais le recouvrement baisse. Les deux modèles doivent encore être améliorés avant de s'appuyer sur leurs masques pour estimer la surface.
