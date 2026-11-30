# Validation du prétraitement vision

Le script suivant produit des preuves visuelles reproductibles sans entraîner
de modèle :

```bash
python -m src.vision.validation.preprocessing
```

Il sélectionne de manière déterministe :

- une radiographie négative ;
- une radiographie positive ;
- une radiographie possédant plusieurs annotations positives.

Pour chaque cas, il illustre l'image normalisée, le masque RLE décodé, leur
superposition, le redimensionnement vers 256 × 256 et la distribution des
intensités. Les sorties sont écrites dans :

```text
artifacts/vision/preprocessing_samples/
```

## Transformations contrôlées

1. Lecture des pixels DICOM.
2. Application de la transformation de modalité et de la fenêtre VOI.
3. Inversion de `MONOCHROME1`.
4. Normalisation min-max dans `[0, 1]`.
5. Redimensionnement avec conservation du rapport d'aspect.
6. Padding centré.
7. Interpolation bilinéaire pour l'image et au plus proche voisin pour le masque.

Les figures démontrent une cohérence technique. Elles ne remplacent pas la
validation anatomique des masques par un spécialiste.
