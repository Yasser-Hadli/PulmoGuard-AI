"""Audit SIIM-ACR inputs and record reproducible, non-clinical anomalies."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pandas as pd
import pydicom

from .config import VisionPaths
from .verification_masques import decode_rle


def _add_anomaly(
    anomalies: list[dict[str, str]], anomaly_type: str, detail: str, image_id: str = ""
) -> None:
    anomalies.append({"type": anomaly_type, "ImageId": image_id, "detail": detail})


def _index_dicoms_for_audit(
    directory: Path, anomalies: list[dict[str, str]]
) -> dict[str, Path]:
    grouped: dict[str, list[Path]] = defaultdict(list)
    for path in directory.rglob("*.dcm"):
        grouped[path.stem].append(path)
    for image_id, paths in grouped.items():
        if len(paths) > 1:
            _add_anomaly(
                anomalies,
                "duplicate_dicom_id",
                f"{len(paths)} files share the same file stem",
                image_id,
            )
    return {image_id: paths[0] for image_id, paths in grouped.items()}


def audit_dataset(paths: VisionPaths, max_dicoms: int | None = None) -> dict[str, Any]:
    """Inspect annotations and DICOM headers/pixels and return an audit report."""
    paths.require_inputs()
    anomalies: list[dict[str, str]] = []
    dicoms = _index_dicoms_for_audit(paths.dicom_dir, anomalies)

    annotations = pd.read_csv(paths.annotations_csv, dtype=str)
    annotations.columns = annotations.columns.str.strip()
    required = {"ImageId", "EncodedPixels"}
    if not required.issubset(annotations.columns):
        raise ValueError(f"Annotation CSV must contain {sorted(required)}")

    for column in required:
        missing = annotations[column].isna() | annotations[column].fillna("").str.strip().eq("")
        for index in annotations.index[missing]:
            _add_anomaly(anomalies, f"missing_{column.lower()}", f"CSV row {index}")
    valid = annotations.dropna(subset=list(required)).copy()
    valid["ImageId"] = valid.ImageId.str.strip()
    valid["EncodedPixels"] = valid.EncodedPixels.str.strip()
    valid = valid[(valid.ImageId != "") & (valid.EncodedPixels != "")]
    grouped = valid.groupby("ImageId", sort=False).EncodedPixels.agg(list).to_dict()

    positive = 0
    negative = 0
    multiple_positive = 0
    for image_id, encoded in grouped.items():
        has_negative = "-1" in encoded
        positive_annotations = [value for value in encoded if value != "-1"]
        if has_negative and positive_annotations:
            _add_anomaly(
                anomalies,
                "contradictory_annotations",
                "Image contains negative and positive annotation rows",
                image_id,
            )
        if positive_annotations:
            positive += 1
            multiple_positive += int(len(positive_annotations) > 1)
        else:
            negative += 1

        shape = (1024, 1024)
        if image_id in dicoms:
            try:
                header = pydicom.dcmread(
                    dicoms[image_id], stop_before_pixels=True, specific_tags=["Rows", "Columns"]
                )
                shape = (int(header.Rows), int(header.Columns))
            except Exception as exc:
                _add_anomaly(
                    anomalies,
                    "dicom_header_error",
                    f"{type(exc).__name__}: {exc}",
                    image_id,
                )
        for encoded_pixels in encoded:
            try:
                decode_rle(encoded_pixels, shape)
            except ValueError as exc:
                _add_anomaly(anomalies, "invalid_rle", str(exc), image_id)

    annotated_ids = set(grouped)
    for image_id in sorted(annotated_ids - set(dicoms)):
        _add_anomaly(anomalies, "annotation_without_dicom", "No matching .dcm file", image_id)
    for image_id in sorted(set(dicoms) - annotated_ids):
        _add_anomaly(anomalies, "dicom_without_annotation", "No matching CSV row", image_id)

    dimensions: Counter[str] = Counter()
    photometric: Counter[str] = Counter()
    decoded = 0
    header_errors = 0
    pixel_errors = 0
    selected = sorted(dicoms.items())
    if max_dicoms is not None:
        selected = selected[:max_dicoms]
    for image_id, path in selected:
        try:
            dataset = pydicom.dcmread(path)
            dimensions[f"{int(dataset.Rows)}x{int(dataset.Columns)}"] += 1
            photometric[str(getattr(dataset, "PhotometricInterpretation", "missing"))] += 1
            try:
                pixels = dataset.pixel_array
                if pixels.ndim != 2:
                    raise ValueError(f"Expected 2 dimensions, received {pixels.ndim}")
                decoded += 1
            except Exception as exc:
                pixel_errors += 1
                _add_anomaly(
                    anomalies,
                    "pixel_decode_error",
                    f"{type(exc).__name__}: {exc}",
                    image_id,
                )
        except Exception as exc:
            header_errors += 1
            _add_anomaly(
                anomalies,
                "dicom_read_error",
                f"{type(exc).__name__}: {exc}",
                image_id,
            )

    anomaly_counts = Counter(item["type"] for item in anomalies)
    return {
        "scope": {
            "dicom_files_found": len(dicoms),
            "dicom_files_inspected": len(selected),
            "annotation_rows": int(len(annotations)),
            "annotated_images": len(grouped),
        },
        "classes": {
            "positive_images": positive,
            "negative_images": negative,
            "multiple_positive_annotations": multiple_positive,
        },
        "dicom": {
            "decoded_pixels": decoded,
            "header_errors": header_errors,
            "pixel_errors": pixel_errors,
            "dimensions": dict(dimensions),
            "photometric_interpretation": dict(photometric),
        },
        "anomaly_counts": dict(sorted(anomaly_counts.items())),
        "anomalies": anomalies,
        "limitations": [
            "Technical consistency does not establish clinical validity.",
            "Patient independence cannot be inferred from anonymized image identifiers.",
            "The audit records no patient-identifying DICOM values.",
        ],
    }


def _markdown(report: dict[str, Any]) -> str:
    scope = report["scope"]
    classes = report["classes"]
    lines = [
        "# Vision dataset audit",
        "",
        "## Scope",
        "",
        f"- DICOM files found: {scope['dicom_files_found']}",
        f"- DICOM files inspected: {scope['dicom_files_inspected']}",
        f"- Annotation rows: {scope['annotation_rows']}",
        f"- Annotated images: {scope['annotated_images']}",
        f"- Positive images: {classes['positive_images']}",
        f"- Negative images: {classes['negative_images']}",
        "",
        "## Anomalies",
        "",
    ]
    if report["anomaly_counts"]:
        lines.extend(
            f"- `{name}`: {count}" for name, count in report["anomaly_counts"].items()
        )
    else:
        lines.append("- No technical anomaly detected in the inspected scope.")
    lines.extend(["", "## Limitations", ""])
    lines.extend(f"- {item}" for item in report["limitations"])
    return "\n".join(lines) + "\n"


def save_audit(report: dict[str, Any], output_dir: Path) -> tuple[Path, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "dataset_audit.json"
    markdown_path = output_dir / "dataset_audit.md"
    json_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    markdown_path.write_text(_markdown(report), encoding="utf-8")
    return json_path, markdown_path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-dicoms",
        type=int,
        default=None,
        help="Inspect only the first N sorted DICOM files; omit for a complete audit.",
    )
    args = parser.parse_args()
    paths = VisionPaths.from_env()
    report = audit_dataset(paths, max_dicoms=args.max_dicoms)
    outputs = save_audit(report, paths.artifacts_dir / "audit")
    print("\n".join(str(path) for path in outputs))


if __name__ == "__main__":
    main()
