"""Tests for textprep.experiments."""

from textprep.experiments import mcnemar_test, tfidf_logreg


def test_mcnemar_identical_models():
    assert mcnemar_test([1, 0, 1], [1, 0, 0], [1, 0, 0])["p_value"] == 1.0


def test_mcnemar_counts():
    result = mcnemar_test([1, 1, 1, 0], [1, 1, 0, 0], [0, 1, 1, 1])
    assert result["a_right_b_wrong"] == 2 and result["a_wrong_b_right"] == 1


def test_tfidf_logreg_learns_a_trivial_task():
    pos, neg = ["good great fine"] * 10, ["bad awful poor"] * 10
    texts, labels = pos + neg, [1] * 10 + [0] * 10
    result = tfidf_logreg(texts, labels, texts, labels, texts, labels, min_df=1)
    assert result["test_accuracy"] == 1.0
