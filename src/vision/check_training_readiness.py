"""Check classification prerequisites without creating or training a model."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

from .classification_data import training_class_balance
from .config import VisionPaths
from .preprocessing import index_dicoms
from .segmentation_dataset import SegmentationDataset, load_annotations, load_splits
from .training_config import load_classification_config
from .validate_splits import validate_split_tables


def readiness_report(config_path: str | Path, sample_count: int = 3) -> dict[str, object]:
    config = load_classification_config(config_path)
    paths = VisionPaths.from_env()
    checks: dict[str, object] = {
        "python": platform.python_version(),
        "configuration": str(config.source),
        "dataset_dir": str(paths.dataset_dir),
        "checks": {},
    }
    results = checks["checks"]
    assert isinstance(results, dict)
    try:
        paths.require_inputs()
        results["dataset_inputs"] = "ok"
        annotations = load_annotations(paths.annotations_csv)
        splits = load_splits(paths.splits_dir)
        dicoms = index_dicoms(paths.dicom_dir)
        validate_split_tables(splits, annotations, dicoms)
        results["split_integrity"] = "ok"
        balance = training_class_balance(paths)
        results["train_balance"] = {
            "positive": balance.positive,
            "negative": balance.negative,
            "positive_weight": balance.positive_weight,
        }
        dataset = SegmentationDataset(
            "train",
            dicom_dir=paths.dicom_dir,
            annotations_csv=paths.annotations_csv,
            splits_dir=paths.splits_dir,
            size=int(config.data["image_size"]),
            paths=dicoms,
            annotations=annotations,
            splits=splits,
        )
        inspected = min(sample_count, len(dataset))
        for index in range(inspected):
            sample = dataset[index]
            expected = (1, int(config.data["image_size"]), int(config.data["image_size"]))
            if sample["image"].shape != expected or sample["mask"].shape != expected:
                raise ValueError(f"Unexpected tensor shape at sample {index}")
        results["decoded_samples"] = inspected
        checks["ready"] = True
    except Exception as exc:
        results["failure"] = f"{type(exc).__name__}: {exc}"
        checks["ready"] = False
    return checks


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/classification.yaml")
    parser.add_argument("--sample-count", type=int, default=3)
    parser.add_argument(
        "--output",
        default="artifacts/vision/classification/readiness.json",
    )
    args = parser.parse_args()
    report = readiness_report(args.config, sample_count=args.sample_count)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    if not report["ready"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
