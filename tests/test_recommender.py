"""Recommender behaviour: returns k items, excludes query, sensible neighbours."""

from __future__ import annotations

import pytest

from src.recommender import ContentRecommender, HybridRecommender


@pytest.mark.parametrize("Model", [ContentRecommender, HybridRecommender])
def test_returns_k_and_excludes_query(tiny_catalog, Model):
    model = Model().fit(tiny_catalog)
    recs = model.recommend(0, k=3)
    assert len(recs) == 3
    ids = [r.product_id for r in recs]
    assert 0 not in ids            # never recommends the query item
    assert len(set(ids)) == len(ids)  # no duplicates


@pytest.mark.parametrize("Model", [ContentRecommender, HybridRecommender])
def test_top_match_is_sibling_headphone(tiny_catalog, Model):
    """Product 0 and 1 are near-identical headphones -> 1 should rank first."""
    model = Model().fit(tiny_catalog)
    recs = model.recommend(0, k=1)
    assert recs[0].product_id == 1


def test_unknown_product_raises(tiny_catalog):
    model = ContentRecommender().fit(tiny_catalog)
    with pytest.raises(KeyError):
        model.recommend(999, k=3)


def test_recommend_before_fit_raises(tiny_catalog):
    model = ContentRecommender()
    with pytest.raises(RuntimeError):
        model.recommend(0, k=3)


def test_scores_are_sorted_descending(tiny_catalog):
    recs = HybridRecommender().fit(tiny_catalog).recommend(3, k=4)
    scores = [r.score for r in recs]
    assert scores == sorted(scores, reverse=True)
