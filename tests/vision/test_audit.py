from pathlib import Path

import pandas as pd

from src.vision.audit_dataset import audit_dataset
from src.vision.config import VisionPaths


def test_audit_records_invalid_dicom_without_crashing(tmp_path: Path):
    dicom_dir = tmp_path / "dicoms"
    dicom_dir.mkdir()
    (dicom_dir / "image-1.dcm").write_bytes(b"not-a-dicom")
    annotations = tmp_path / "train-rle.csv"
    pd.DataFrame({"ImageId": ["image-1"], "EncodedPixels": ["-1"]}).to_csv(
        annotations, index=False
    )
    paths = VisionPaths(
        dataset_dir=tmp_path,
        dicom_dir=dicom_dir,
        annotations_csv=annotations,
        artifacts_dir=tmp_path / "artifacts",
        splits_dir=tmp_path / "artifacts" / "splits",
    )
    report = audit_dataset(paths)
    assert report["scope"]["dicom_files_found"] == 1
    assert report["classes"]["negative_images"] == 1
    assert report["anomaly_counts"]["dicom_read_error"] == 1
