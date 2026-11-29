# Checklist avant entraînement

L'entraînement ne doit commencer que lorsque les points suivants sont validés :

- [ ] dataset externe disponible en lecture seule ;
- [ ] audit complet généré et anomalies examinées ;
- [ ] exemples négatif, positif et multi-annotations inspectés ;
- [ ] partitions train/validation/test sans chevauchement ;
- [ ] proportion des classes documentée ;
- [ ] DataLoader capable de décoder plusieurs images réelles ;
- [ ] configuration `classification.yaml` approuvée ;
- [ ] espace disque suffisant pour les checkpoints ;
- [ ] test final réservé à l'évaluation finale.

La commande suivante contrôle les prérequis sans instancier ResNet et sans
lancer d'epoch :

```bash
python -m src.vision.check_training_readiness
```

Le résultat est écrit dans :

```text
artifacts/vision/classification/readiness.json
```
