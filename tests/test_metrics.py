import numpy as np
import pandas as pd
import pytest

from birdid.evaluation import metrics

REL = [1, 0, 1, 0, 0, 1]  # relevant at ranks 1, 3, 6


def test_precision_and_recall_at_k():
    assert metrics.precision_at_k(REL, 1) == 1.0
    assert metrics.precision_at_k(REL, 3) == pytest.approx(2 / 3)
    assert metrics.precision_at_k(REL, 10) == pytest.approx(3 / 10)  # missing ranks count as misses
    assert metrics.recall_at_k(REL, 3, n_relevant=4) == pytest.approx(2 / 4)


def test_average_precision_divides_by_all_relevant():
    # P@1 = 1, P@3 = 2/3, P@6 = 3/6; a 4th relevant recording is never retrieved
    assert metrics.average_precision(REL, 4) == pytest.approx((1 + 2 / 3 + 1 / 2) / 4)
    assert metrics.average_precision(REL, 3) == pytest.approx((1 + 2 / 3 + 1 / 2) / 3)
    assert metrics.average_precision([0, 0], 2) == 0.0
    assert metrics.average_precision([1, 1], 2) == 1.0


def test_r_precision_and_reciprocal_rank():
    assert metrics.r_precision(REL, 3) == pytest.approx(2 / 3)
    assert metrics.reciprocal_rank([0, 0, 1]) == pytest.approx(1 / 3)
    assert metrics.reciprocal_rank([0, 0]) == 0.0


def test_11_point_interpolated_curve():
    curve = metrics.pr_curve_11pt(REL, 4)
    # recall 0.25 @ P 1, 0.5 @ P 2/3, 0.75 @ P 1/2; recall 1.0 never reached
    expected = [1, 1, 1, 2 / 3, 2 / 3, 2 / 3, 0.5, 0.5, 0, 0, 0]
    np.testing.assert_allclose(curve, expected, atol=1e-9)
    assert metrics.pr_curve_11pt([0, 0], 2).sum() == 0


def test_topk_species_accuracy():
    assert metrics.topk_species_accuracy(["A", "B"], "B", 1) == 0.0
    assert metrics.topk_species_accuracy(["A", "B"], "B", 3) == 1.0


def test_per_species_and_confusion():
    df = pd.DataFrame({"species": ["A", "A", "B"], "ap": [1.0, 0.5, 0.25], "predicted_species": ["A", "B", "B"]})
    ps = metrics.per_species(df, ["ap"])
    assert ps.loc["A", "ap"] == pytest.approx(0.75) and ps.loc["A", "queries"] == 2
    cm = metrics.confusion_matrix(df["species"], df["predicted_species"], ["A", "B", "C"])
    assert cm.loc["A", "B"] == 1 and cm.loc["B", "B"] == 1 and cm.loc["C"].sum() == 0
