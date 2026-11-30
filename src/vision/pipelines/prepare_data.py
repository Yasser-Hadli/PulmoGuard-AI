"""Run the complete pre-training data preparation workflow."""

from __future__ import annotations

import argparse

from ..config import VisionPaths
from ..data.audit import audit_dataset, save_audit
from ..data.regression_targets import generate_targets
from ..data.splits import build_splits
from ..validation.preprocessing import generate_preprocessing_evidence


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--max-audit-dicoms",
        type=int,
        default=None,
        help="Optional audit sample limit; omit to inspect the complete dataset.",
    )
    parser.add_argument(
        "--skip-regression-targets",
        action="store_true",
        help="Prepare classification/segmentation data without regression CSV files.",
    )
    args = parser.parse_args()

    paths = VisionPaths.from_env()
    paths.require_inputs()
    report = audit_dataset(paths, max_dicoms=args.max_audit_dicoms)
    save_audit(report, paths.artifacts_dir / "audit")
    build_splits(paths.annotations_csv, paths.splits_dir)
    generate_preprocessing_evidence(paths)
    if not args.skip_regression_targets:
        generate_targets(paths)
    print(f"Vision data preparation completed in {paths.artifacts_dir}")


if __name__ == "__main__":
    main()
