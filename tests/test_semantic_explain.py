"""Semantic search + explainer smoke tests (work with or without neural deps)."""

from __future__ import annotations

from src.semantic import SemanticRecommender
from src.explain import Explainer


def test_semantic_returns_k_results(tiny_catalog):
    sem = SemanticRecommender().fit(tiny_catalog)
    hits = sem.search("wireless headphones for travel", k=3)
    assert len(hits) == 3
    # the headphone products (0 or 1) should surface for this query
    ids = {h.product_id for h in hits}
    assert ids & {0, 1}


def test_semantic_empty_query(tiny_catalog):
    sem = SemanticRecommender().fit(tiny_catalog)
    assert sem.search("   ", k=3) == []


def test_explainer_shared_tags(tiny_catalog):
    ex = Explainer(tiny_catalog)
    facts = ex.facts(0, 1)  # two AudioPeak headphones
    assert facts.same_subcategory
    assert facts.same_brand
    assert "wireless" in facts.shared_tags
    text = ex.explain(0, 1)
    assert "AudioPeak" in text and "headphones" in text.lower()


def test_explainer_handles_unrelated(tiny_catalog):
    ex = Explainer(tiny_catalog)
    facts = ex.facts(0, 5)  # headphones vs vase
    assert not facts.same_subcategory
    # still produces a non-empty explanation
    assert ex.explain(0, 5).strip()
