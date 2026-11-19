"""Contrôles des annotations SIIM-ACR et exemple de superposition DICOM."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pydicom
from pydicom.pixels import apply_voi_lut

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "Dataset"
SHAPE = (1024, 1024)  # Dimensions du masque d'origine SIIM-ACR (lignes, colonnes).


def decode_rle(rle, shape):
    """Décode les distances relatives SIIM, en parcourant l'image par colonnes."""
    if not isinstance(rle, str) or not rle.strip():
        raise ValueError("annotation manquante")
    rle = rle.strip()
    flat = np.zeros(shape[0] * shape[1], dtype=np.uint8)
    if rle == "-1":
        return flat.reshape(shape, order="F")
    try:
        values = [int(value) for value in rle.split()]
    except ValueError as exc:
        raise ValueError("RLE non entier") from exc
    if not values or len(values) % 2:
        raise ValueError("le RLE doit contenir des paires décalage/longueur")
    end = 0
    for offset, length in zip(values[::2], values[1::2]):
        if offset < 0 or length <= 0:
            raise ValueError("décalage négatif ou longueur non positive")
        start = end + offset
        end = start + length
        if end > flat.size:
            raise ValueError("RLE hors des limites du masque")
        flat[start:end] = 1
    return flat.reshape(shape, order="F")


def fusionner(annotations, shape):
    mask = np.zeros(shape, dtype=np.uint8)
    for rle in annotations:
        mask |= decode_rle(rle, shape)
    return mask


def lire_image(path):
    ds = pydicom.dcmread(path)
    pixels = ds.pixel_array
    if pixels.ndim != 2 or pixels.shape != SHAPE:
        raise ValueError(f"dimensions DICOM {pixels.shape}, attendues {SHAPE}")
    # Présentation DICOM : fenêtre VOI si disponible et inversion MONOCHROME1.
    pixels = apply_voi_lut(pixels, ds)
    if ds.PhotometricInterpretation == "MONOCHROME1":
        pixels = pixels.max() + pixels.min() - pixels
    return pixels


def main():
    annotations = pd.read_csv(DATASET / "train-rle.csv", dtype=str)
    annotations.columns = annotations.columns.str.strip()
    if not {"ImageId", "EncodedPixels"}.issubset(annotations.columns):
        raise ValueError("Colonnes ImageId et EncodedPixels requises")
    for column in ("ImageId", "EncodedPixels"):
        annotations[column] = annotations[column].str.strip()

    paths = {}
    duplicates = 0
    for path in (DATASET / "dicom-images-train").rglob("*.dcm"):
        if path.stem in paths:
            duplicates += 1
        else:
            paths[path.stem] = path
    missing_ids = annotations.ImageId.isna() | annotations.ImageId.eq("")
    missing_rle = annotations.EncodedPixels.isna() | annotations.EncodedPixels.eq("")
    invalid = []
    for index, rle in annotations.loc[~missing_rle, "EncodedPixels"].items():
        try:
            decode_rle(rle, SHAPE)
        except ValueError:
            invalid.append(index)
    valid = annotations.loc[~missing_ids & ~missing_rle & ~annotations.index.isin(invalid)].copy()
    groups = valid.groupby("ImageId", sort=False).EncodedPixels
    positive = groups.apply(lambda values: (values != "-1").any())
    mixed = groups.apply(lambda values: (values == "-1").any() and (values != "-1").any())
    counts = groups.apply(lambda values: (values != "-1").sum())
    multiple = counts[counts > 1]
    unmatched = set(valid.ImageId) - paths.keys()
    unannotated = paths.keys() - set(annotations.ImageId.dropna())
    print(f"DICOM : {len(paths)} ; noms dupliqués : {duplicates}")
    print(f"Images annotées valides : {len(positive)} ; positives : {positive.sum()} ; négatives : {(~positive).sum()}")
    print(f"Images à plusieurs annotations positives : {len(multiple)} ; annotations contradictoires : {mixed.sum()}")
    print(f"Lignes sans identifiant : {missing_ids.sum()} ; annotations manquantes : {missing_rle.sum()} ; RLE invalides : {len(invalid)}")
    print(f"Images annotées sans DICOM : {len(unmatched)} ; DICOM sans annotation : {len(unannotated)}")

    def selection(ids, name):
        for image_id in ids:
            if image_id in paths and not mixed[image_id]:
                image = lire_image(paths[image_id])
                mask = fusionner(groups.get_group(image_id), image.shape)
                pixels = int(mask.sum())
                print(f"{name} : dimensions {mask.shape}, annotations {len(groups.get_group(image_id))}, pixels positifs {pixels}, surface {100 * pixels / mask.size:.3f} %")
                return image, mask
        raise ValueError(f"Aucun exemple disponible : {name}")

    image, mask = selection(positive[positive].index, "Exemple positif")
    if not mask.any():
        raise ValueError("Masque positif vide")
    _, negative_mask = selection(positive[~positive].index, "Exemple négatif")
    if negative_mask.any():
        raise ValueError("Masque négatif non vide")
    _, multiple_mask = selection(multiple.index, "Exemple multi-annotations")
    if not multiple_mask.any():
        raise ValueError("Masque multi-annotations vide")

    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Radiographie originale")
    axes[1].imshow(image, cmap="gray")
    axes[1].imshow(np.ma.masked_where(mask == 0, mask), cmap="Reds", vmin=0, vmax=1, alpha=0.5, interpolation="nearest")
    axes[1].set_title("Masque superposé — vérification visuelle requise")
    for ax in axes:
        ax.axis("off")
    fig.tight_layout()
    output = DATASET / "visualisations" / "masque_exemple.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Visualisation : {output}")
    print("Orientation : masque et image affichés sans rotation ni miroir ; position anatomique à vérifier par un spécialiste.")


if __name__ == "__main__":
    main()
