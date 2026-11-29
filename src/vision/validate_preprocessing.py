"""Create deterministic visual evidence for the vision preprocessing pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import VisionPaths
from .preprocessing import index_dicoms, read_dicom, resize
from .segmentation_dataset import load_annotations
from .verification_masques import merge_masks


def select_examples(annotations: dict[str, list[str]]) -> dict[str, str]:
    """Select stable negative, positive, and multi-annotation examples."""
    categories: dict[str, str] = {}
    for image_id in sorted(annotations):
        values = annotations[image_id]
        positive_count = sum(value != "-1" for value in values)
        category = "negative" if positive_count == 0 else "multiple" if positive_count > 1 else "positive"
        categories.setdefault(category, image_id)
        if len(categories) == 3:
            break
    missing = {"negative", "positive", "multiple"} - set(categories)
    if missing:
        raise ValueError(f"Unable to select preprocessing examples: {sorted(missing)}")
    return categories


def _save_figure(
    category: str,
    image: np.ndarray,
    mask: np.ndarray,
    resized_image: np.ndarray,
    resized_mask: np.ndarray,
    output_path: Path,
) -> None:
    figure, axes = plt.subplots(2, 3, figsize=(13, 8))
    axes[0, 0].imshow(image, cmap="gray", vmin=0, vmax=1)
    axes[0, 0].set_title("Image normalisée")
    axes[0, 1].imshow(mask, cmap="gray", vmin=0, vmax=1)
    axes[0, 1].set_title("Masque original")
    axes[0, 2].imshow(image, cmap="gray", vmin=0, vmax=1)
    if mask.any():
        axes[0, 2].imshow(
            np.ma.masked_where(mask == 0, mask),
            cmap="Reds",
            alpha=0.45,
            interpolation="nearest",
        )
    axes[0, 2].set_title("Superposition")
    axes[1, 0].imshow(resized_image, cmap="gray", vmin=0, vmax=1)
    axes[1, 0].set_title("Image redimensionnée")
    axes[1, 1].imshow(resized_mask, cmap="gray", vmin=0, vmax=1)
    axes[1, 1].set_title("Masque redimensionné")
    axes[1, 2].hist(image.ravel(), bins=40)
    axes[1, 2].set_title("Distribution des intensités")
    for axis in axes.ravel()[:5]:
        axis.axis("off")
    figure.suptitle(f"Prétraitement — exemple {category}")
    figure.tight_layout()
    figure.savefig(output_path, dpi=140, bbox_inches="tight")
    plt.close(figure)


def generate_preprocessing_evidence(
    paths: VisionPaths, image_size: int = 256
) -> tuple[Path, list[dict[str, object]]]:
    paths.require_inputs()
    dicoms = index_dicoms(paths.dicom_dir)
    annotations = load_annotations(paths.annotations_csv)
    selected = select_examples(annotations)
    output_dir = paths.artifacts_dir / "preprocessing_samples"
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest: list[dict[str, object]] = []

    for category, image_id in selected.items():
        if image_id not in dicoms:
            raise ValueError(f"Selected image has no DICOM file: {image_id}")
        image, shape = read_dicom(dicoms[image_id])
        mask = merge_masks(annotations[image_id], shape)
        resized_image = resize(image, image_size)
        resized_mask = resize(mask, image_size, mask=True)
        output_path = output_dir / f"{category}.png"
        _save_figure(category, image, mask, resized_image, resized_mask, output_path)
        manifest.append(
            {
                "category": category,
                "ImageId": image_id,
                "original_shape": list(shape),
                "output_shape": [image_size, image_size],
                "intensity_min": float(image.min()),
                "intensity_max": float(image.max()),
                "intensity_mean": float(image.mean()),
                "mask_pixels": int(mask.sum()),
                "surface_pct": float(100 * mask.sum() / mask.size),
                "figure": str(output_path),
            }
        )

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest_path, manifest


def main() -> None:
    manifest_path, manifest = generate_preprocessing_evidence(VisionPaths.from_env())
    print(f"Generated {len(manifest)} examples: {manifest_path}")


if __name__ == "__main__":
    main()
