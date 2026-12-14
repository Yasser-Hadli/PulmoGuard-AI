# Régression de surface · V1, V2 et U-Net V4

Les erreurs sont en points de pourcentage de la radio originale. Les petites zones ont une surface annotée supérieure à zéro et inférieure ou égale à 0.4999 %.

Checkpoints de validation : V1 époque 1, V2 époque 3. V2 reprend V1 et dégèle layer4.

## Validation

| Radios | Effectif | MAE V1 | MAE V2 | MAE U-Net V4 |
|---|---:|---:|---:|---:|
| Positives | 357 | 1.047 | 0.808 | 0.956 |
| Petites zones | 115 | 0.296 | 0.312 | 0.675 |
| Négatives | 1244 | 0.071 | 0.094 | 0.462 |

MAE équilibrée positives/négatives : 0.559 en V1 et 0.451 en V2.
Biais sur les positives (prédiction moins annotation) : -0.890 en V1 et -0.595 en V2.

## Test interne

| Radios | Effectif | MAE V1 | MAE V2 | MAE U-Net V4 |
|---|---:|---:|---:|---:|
| Positives | 357 | 0.990 | 0.857 | 1.023 |
| Petites zones | 115 | 0.254 | 0.267 | 0.769 |
| Négatives | 1245 | 0.059 | 0.079 | 0.418 |

MAE équilibrée positives/négatives : 0.524 en V1 et 0.468 en V2.
Biais sur les positives (prédiction moins annotation) : -0.851 en V1 et -0.620 en V2.

**V2 obtient la MAE équilibrée la plus faible sur la validation.** Les résultats de test sont présentés séparément avec les checkpoints déjà fixés.
