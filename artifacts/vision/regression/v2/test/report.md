# Estimation de surface sur le test interne

Régresseur V2, époque 3. U-Net V4 au seuil 0.30 avec un filtre de 128 pixels.
Les deux méthodes sont comparées au même pourcentage annoté par RLE sur la radio d’origine.
Petits masques : cibles positives ne dépassant pas 0.4999 %, limite fixée sur le train.

| Radios | Effectif | MAE régresseur (points) | MAE U-Net (points) |
|---|---:|---:|---:|
| Positives | 357 | 0.857 | 1.023 |
| Négatives | 1245 | 0.079 | 0.418 |
| Petites zones | 115 | 0.267 | 0.769 |
