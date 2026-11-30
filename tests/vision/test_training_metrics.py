import pytest

from src.vision.training.engine import binary_metrics


def test_binary_metrics_reports_expected_confusion_matrix():
    metrics = binary_metrics([0, 0, 1, 1], [0.1, 0.7, 0.8, 0.2], threshold=0.5)
    assert metrics["true_negative"] == 1
    assert metrics["false_positive"] == 1
    assert metrics["false_negative"] == 1
    assert metrics["true_positive"] == 1
    assert metrics["accuracy"] == pytest.approx(0.5)


def test_binary_metrics_rejects_empty_inputs():
    with pytest.raises(ValueError):
        binary_metrics([], [], threshold=0.5)
