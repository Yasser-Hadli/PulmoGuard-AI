import pandas as pd
import pytest

from src.vision.validation.thresholds import build_threshold_table, select_threshold


def test_threshold_table_reports_expected_confusion_counts() -> None:
    table = build_threshold_table(
        labels=[0, 0, 1, 1],
        probabilities=[0.1, 0.4, 0.35, 0.8],
        thresholds=[0.3, 0.5],
    )
    at_half = table.loc[table.threshold == 0.5].iloc[0]
    assert at_half.true_negative == 2
    assert at_half.false_positive == 0
    assert at_half.false_negative == 1
    assert at_half.true_positive == 1
    assert at_half.recall == pytest.approx(0.5)
    assert at_half.specificity == pytest.approx(1.0)


def test_threshold_selection_can_maximize_f1_or_enforce_recall() -> None:
    table = build_threshold_table(
        labels=[0, 0, 1, 1],
        probabilities=[0.1, 0.4, 0.35, 0.8],
        thresholds=[0.3, 0.5],
    )
    assert select_threshold(table, metric="f1").threshold == pytest.approx(0.3)
    assert select_threshold(table, minimum_recall=0.9).threshold == pytest.approx(0.3)


def test_threshold_table_rejects_invalid_probabilities() -> None:
    with pytest.raises(ValueError, match="Probabilities"):
        build_threshold_table([0, 1], [0.2, 1.2], [0.5])


def test_threshold_selection_rejects_incomplete_table() -> None:
    with pytest.raises(ValueError, match="incomplete"):
        select_threshold(pd.DataFrame({"threshold": [0.5]}))
