"""Train both V3 variants, then regenerate their validation reports."""

from __future__ import annotations

import fcntl
from pathlib import Path
import subprocess
import sys


def main() -> None:
    root = Path("artifacts/vision/classification")
    root.mkdir(parents=True, exist_ok=True)
    with (root / "v3.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit("Un entraînement V3 est déjà en cours.")

        for variant in ("v3a", "v3b"):
            output = root / variant
            analysis = output / "threshold_analysis"
            if (output / "analysis_complete").exists():
                continue
            config = f"configs/classification_{variant}.yaml"
            if not (output / "training_complete").exists():
                print(f"Entraînement {variant.upper()}", flush=True)
                subprocess.run(
                    [sys.executable, "-m", "src.vision.pipelines.train_classification",
                     "--config", config, "--resume", str(output / "training_state.pt")],
                    check=True,
                )
                (output / "training_complete").touch()
            print(f"Validation {variant.upper()}", flush=True)
            subprocess.run(
                [sys.executable, "-m", "src.vision.pipelines.analyze_classification_thresholds",
                 "--config", config, "--output-dir", str(analysis)],
                check=True,
            )
            (output / "analysis_complete").touch()

        subprocess.run(
            [sys.executable, "-m", "src.vision.pipelines.compare_classification_v3"],
            check=True,
        )


if __name__ == "__main__":
    main()
