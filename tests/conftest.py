"""Shared pytest fixtures: a tiny, fast, deterministic catalog."""

from __future__ import annotations

import pandas as pd
import pytest


@pytest.fixture
def tiny_catalog() -> pd.DataFrame:
    """
    A 6-product catalog with hand-known relationships so tests can assert exact
    behaviour without depending on the full 5k generator.
    """
    rows = [
        # two near-identical wireless headphones (should be each other's top match)
        dict(id=0, name="AudioPeak Studio Headphones", category="electronics",
             subcategory="headphones", brand="AudioPeak", price=199.99, color="black",
             material="plastic", description="Wireless noise-cancelling over-ear headphones.",
             tags="wireless|noise-cancelling|over-ear"),
        dict(id=1, name="AudioPeak Pro Headphones", category="electronics",
             subcategory="headphones", brand="AudioPeak", price=209.99, color="white",
             material="plastic", description="Wireless noise-cancelling headphones for travel.",
             tags="wireless|noise-cancelling|travel"),
        # a speaker (same category, different subcategory)
        dict(id=2, name="BassForge Boom Speaker", category="electronics",
             subcategory="speakers", brand="BassForge", price=89.99, color="black",
             material="fabric", description="Portable bluetooth speaker, waterproof.",
             tags="wireless|bluetooth|portable"),
        # two running shoes (fashion)
        dict(id=3, name="Stride Cloud Running Shoe", category="fashion",
             subcategory="running_shoes", brand="Stride", price=129.99, color="red",
             material="mesh", description="Lightweight cushioned running shoe.",
             tags="running|lightweight|cushioned"),
        dict(id=4, name="PaceLab Tempo Runner", category="fashion",
             subcategory="running_shoes", brand="PaceLab", price=139.99, color="blue",
             material="knit", description="Responsive breathable running shoe for marathons.",
             tags="running|breathable|marathon"),
        # a vase (home decor, very different)
        dict(id=5, name="CasaVera Bloom Vase", category="home_decor",
             subcategory="vases", brand="CasaVera", price=39.99, color="white",
             material="ceramic", description="Handmade ceramic vase, minimal centerpiece.",
             tags="decorative|minimal|handmade"),
    ]
    return pd.DataFrame(rows)
