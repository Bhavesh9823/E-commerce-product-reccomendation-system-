"""
Content-based recommender classes (clean OOP).

Hierarchy
---------
    Recommender (ABC)            -- defines fit() / recommend() contract
      |-- ContentRecommender     -- variant A: pure cosine over fused features
      |-- HybridRecommender      -- variant B: content + price/brand business signals

Both operate item->item ("more like this"): given a product id, return the k
most similar *other* products. The query item is always excluded from its own
recommendations. Scores are returned alongside ids so the API/UI and the
evaluator can rank and explain results.

The split between A and B exists specifically to power the offline A/B
comparison in ``evaluate.py``: B adds hand-crafted re-ranking signals on top of
A's representation, and we measure whether that actually helps on the labelled
query set.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.config import CONFIG, HybridWeights
from src.features import FeatureBuilder, FeatureMatrix


@dataclass
class Recommendation:
    """A single scored recommendation."""

    product_id: int
    score: float


class Recommender(ABC):
    """Abstract base: every recommender learns from a catalog and ranks items."""

    def __init__(self, cfg=CONFIG):
        self.cfg = cfg
        self.df: pd.DataFrame | None = None
        self.features: FeatureMatrix | None = None
        self._fitted = False

    @abstractmethod
    def fit(self, df: pd.DataFrame, feature_builder: FeatureBuilder | None = None) -> "Recommender":
        """Learn whatever the model needs from the catalog."""

    @abstractmethod
    def _score(self, product_id: int) -> np.ndarray:
        """Return a similarity score for every row in the catalog (length n)."""

    def recommend(self, product_id: int, k: int | None = None) -> list[Recommendation]:
        """
        Return the top-k most similar products to ``product_id`` (excluding it).

        Raises
        ------
        KeyError if the product id is not in the fitted catalog.
        """
        if not self._fitted:
            raise RuntimeError("recommend() called before fit().")
        if product_id not in self.features.id_to_row:
            raise KeyError(f"Unknown product_id: {product_id}")

        k = k or self.cfg.default_k
        scores = self._score(product_id)

        query_row = self.features.id_to_row[product_id]
        scores[query_row] = -np.inf  # never recommend the query item itself

        # argpartition for top-k then sort those k (faster than full sort).
        k = min(k, len(scores) - 1)
        top_idx = np.argpartition(-scores, k)[:k]
        top_idx = top_idx[np.argsort(-scores[top_idx])]

        return [
            Recommendation(product_id=self.features.row_to_id[i], score=float(scores[i]))
            for i in top_idx
        ]


class ContentRecommender(Recommender):
    """
    Variant A: pure content-based filtering.

    Similarity = cosine similarity between fused TF-IDF + categorical + price
    feature vectors. Simple, transparent, and a strong baseline.
    """

    def __init__(self, cfg=CONFIG):
        super().__init__(cfg)

    def fit(self, df: pd.DataFrame, feature_builder: FeatureBuilder | None = None) -> "ContentRecommender":
        self.df = df.reset_index(drop=True)
        fb = feature_builder or FeatureBuilder(cfg=self.cfg)
        # If a fitted builder/matrix is reused across models we keep it; else build.
        self.feature_builder = fb
        self.features = fb.fit_transform(self.df)
        self._fitted = True
        return self

    def _score(self, product_id: int) -> np.ndarray:
        row = self.features.id_to_row[product_id]
        query_vec = self.features.matrix[row]
        # cosine_similarity handles sparse rows; returns shape (1, n).
        return cosine_similarity(query_vec, self.features.matrix).ravel()


class HybridRecommender(Recommender):
    """
    Variant B: content similarity + explicit business signals.

    Final score = w_content * cosine
                + w_price    * price_proximity(query, candidate)
                + w_brand    * 1[same brand]

    price_proximity = 1 - |p_q - p_c| / max_price  (closer price -> higher).

    Rationale: two items can share text/category yet sit at very different price
    tiers or brands; shoppers often want comparable alternatives. These signals
    are easy to state, easy to explain, and let us test (offline) whether such
    re-ranking beats the pure-content baseline.
    """

    def __init__(self, weights: HybridWeights | None = None, cfg=CONFIG):
        super().__init__(cfg)
        self.weights = weights or cfg.hybrid_weights

    def fit(self, df: pd.DataFrame, feature_builder: FeatureBuilder | None = None) -> "HybridRecommender":
        self.df = df.reset_index(drop=True)
        fb = feature_builder or FeatureBuilder(cfg=self.cfg)
        self.feature_builder = fb
        self.features = fb.fit_transform(self.df)

        # Pre-compute aligned numpy arrays indexed by feature-matrix row.
        n = len(self.df)
        self._price = np.zeros(n)
        self._brand = np.empty(n, dtype=object)
        for pid, r in self.features.id_to_row.items():
            rec = self.df.loc[self.df["id"] == pid].iloc[0]
            self._price[r] = rec["price"]
            self._brand[r] = rec["brand"]
        self._max_price = float(self._price.max()) or 1.0

        self._fitted = True
        return self

    def _score(self, product_id: int) -> np.ndarray:
        row = self.features.id_to_row[product_id]
        content = cosine_similarity(self.features.matrix[row], self.features.matrix).ravel()

        # Price proximity in [0, 1].
        price_prox = 1.0 - np.abs(self._price - self._price[row]) / self._max_price
        # Brand match indicator.
        brand_match = (self._brand == self._brand[row]).astype(float)

        w = self.weights
        return w.content * content + w.price_proximity * price_prox + w.brand_match * brand_match
