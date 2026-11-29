# Modèle de classification

La baseline utilise ResNet18 avec une seule sortie binaire. Le réseau reçoit
des radiographies normalisées de forme `[B, 1, H, W]` et retourne un logit par
image.

La stratégie par défaut remplace la première convolution RGB par une
convolution à un canal. Lorsque les poids ImageNet sont utilisés, les trois
filtres RGB sont moyennés afin de conserver les caractéristiques visuelles
pré-apprises. Une stratégie alternative peut répéter le canal gris trois fois.

La sigmoïde n'est pas incluse dans le modèle : `BCEWithLogitsLoss` l'applique
de manière numériquement stable pendant l'entraînement. Pour l'inférence :

```python
probabilities = torch.sigmoid(logits)
```

Ce modèle est une baseline technique. Ses sorties ne constituent pas un
diagnostic médical.
