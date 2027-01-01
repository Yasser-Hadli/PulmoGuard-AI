import json
from pathlib import Path

import numpy as np
import pytest

from src.vision.pipelines.vision_demo import MASK_STATES, apply_classifier_gate

RELEASE = json.loads(Path("vision/demo_release.json").read_text(encoding="utf-8"))


def zone():
    mask = np.zeros((8, 8), dtype=bool)
    mask[2:5, 2:5] = True
    return mask


def test_gate_suppresses_a_zone_below_the_classifier_threshold() -> None:
    shown, state = apply_classifier_gate(zone(), score=0.02, gate_threshold=0.0555)
    assert state == "mask_suppressed" and not shown.any()


def test_gate_keeps_the_zone_at_or_above_the_threshold() -> None:
    for score in (0.0555, 0.9):
        shown, state = apply_classifier_gate(zone(), score=score, gate_threshold=0.0555)
        assert state == "ok" and np.array_equal(shown, zone())


def test_empty_mask_is_not_reported_as_suppressed() -> None:
    empty = np.zeros((8, 8), dtype=bool)
    assert apply_classifier_gate(empty, score=0.01, gate_threshold=0.0555)[1] == "mask_empty"
    assert apply_classifier_gate(empty, score=0.9, gate_threshold=0.0555)[1] == "mask_empty"


def test_without_gate_the_mask_is_unchanged() -> None:
    shown, state = apply_classifier_gate(zone(), score=None)
    assert state == "ok" and np.array_equal(shown, zone())
    assert set(MASK_STATES) == {"ok", "mask_empty", "mask_suppressed"}


def test_release_uses_the_retained_models_and_a_consistent_gate() -> None:
    classification, segmentation = RELEASE["classification"], RELEASE["segmentation"]
    assert (classification["model"], segmentation["model"], RELEASE["regression"]["model"]) == ("V8", "V9", "V7b_ft")
    gate = segmentation["gate"]
    assert gate["classifier"] == classification["model"]
    assert gate["checkpoint"] == classification["checkpoint"]
    # The gate is more permissive than the decision threshold: it only removes confident negatives.
    assert 0 < gate["threshold"] < classification["threshold"] < 1
    assert segmentation["threshold"] == pytest.approx(0.30) and segmentation["minimum_pixels"] == 128


def test_release_keeps_previous_main_models_as_alternatives() -> None:
    names = lambda key: {entry["model"] for entry in RELEASE[key]}  # noqa: E731
    assert "V3B" in names("classification_alternatives")
    assert "V4" in names("segmentation_alternatives")
    assert "V2" in names("regression_alternatives")
    for key in ("classification_alternatives", "segmentation_alternatives", "regression_alternatives"):
        models = [entry["model"] for entry in RELEASE[key]]
        assert len(models) == len(set(models))
