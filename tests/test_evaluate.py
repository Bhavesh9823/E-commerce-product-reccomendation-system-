"""Metric tests on tiny, hand-computed fixtures (the math must be exactly right)."""

from __future__ import annotations

import numpy as np

from src.evaluate import (
    precision_at_k,
    recall_at_k,
    dcg_at_k,
    ndcg_at_k,
    bootstrap_ci,
    paired_sign_test_p,
)


def test_precision_at_k():
    recs = [1, 2, 3, 4]
    relevant = {2, 4, 9}
    # top-4 contains 2 relevant -> 2/4 = 0.5
    assert precision_at_k(recs, relevant, 4) == 0.5
    # top-2 contains only id 2 -> 1/2 = 0.5
    assert precision_at_k(recs, relevant, 2) == 0.5


def test_recall_at_k():
    recs = [1, 2, 3, 4]
    relevant = {2, 4, 9}
    # 2 of 3 relevant captured -> 2/3
    assert recall_at_k(recs, relevant, 4) == 2 / 3


def test_ndcg_perfect_ranking_is_one():
    relevant = {10, 20}
    recs = [10, 20, 30, 40]  # both relevant at the very top
    assert ndcg_at_k(recs, relevant, 4) == 1.0


def test_ndcg_matches_hand_computation():
    relevant = {10, 20}
    recs = [99, 10, 20]  # one irrelevant first, then both relevant
    # DCG = 1/log2(3) + 1/log2(4) = 0.6309 + 0.5 = 1.1309
    # IDCG = 1/log2(2) + 1/log2(3) = 1 + 0.6309 = 1.6309
    expected = (1 / np.log2(3) + 1 / np.log2(4)) / (1 + 1 / np.log2(3))
    assert abs(ndcg_at_k(recs, relevant, 3) - expected) < 1e-9


def test_empty_relevant_set_is_zero():
    assert precision_at_k([1, 2], set(), 2) == 0.0
    assert recall_at_k([1, 2], set(), 2) == 0.0
    assert ndcg_at_k([1, 2], set(), 2) == 0.0


def test_bootstrap_ci_brackets_mean():
    deltas = np.array([0.1, 0.2, 0.15, 0.05, 0.12])
    mean, lo, hi = bootstrap_ci(deltas, n_boot=2000, seed=1)
    assert lo <= mean <= hi
    assert abs(mean - deltas.mean()) < 1e-9


def test_sign_test_all_positive_is_significant():
    deltas = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    # all B>A: p = 2 * (1/2^5) = 0.0625
    assert abs(paired_sign_test_p(deltas) - 2 * (1 / 32)) < 1e-9


def test_sign_test_no_difference():
    assert paired_sign_test_p(np.zeros(5)) == 1.0
