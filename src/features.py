"""
Feature engineering: turn a product catalog into a numeric feature matrix.

Design
------
We build several *independent* sub-spaces and then fuse them into one weighted
vector so that cosine similarity over the result reflects a tunable blend of
signals:

    [ text (TF-IDF) | category one-hot | brand | color | material | price ]

Each block is L2-normalised on its own, then multiplied by a configurable
weight (see ``config.FeatureWeights``) before horizontal concatenation. Per-block
normalisation matters: without it, the high-dimensional sparse TF-IDF block
would dominate the handful of one-hot columns purely because of magnitude, and
the weights would be meaningless. Normalising first makes each weight an honest
"share of voice" knob.

The class deliberately separates ``fit`` (learn vocabulary/categories/scale on
the catalog) from ``transform`` (project new rows), mirroring scikit-learn so it
composes cleanly and avoids train/serve skew.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler, normalize

from src.config import CONFIG, FeatureWeights


def _tags_to_text(tags: str) -> str:
    """'wireless|bluetooth' -> 'wireless bluetooth' for TF-IDF tokenisation."""
    return " ".join(str(tags).split("|"))


@dataclass
class FeatureMatrix:
    """Bundle of the fused matrix plus the id<->row index mapping."""

    matrix: sparse.csr_matrix          # shape (n_products, n_features)
    id_to_row: dict[int, int]
    row_to_id: dict[int, int]
    n_features: int


class FeatureBuilder:
    """
    Builds and stores the multi-attribute feature representation.

    Parameters
    ----------
    weights:
        Per-block contribution to the fused vector. Exposed so the blend can be
        tuned and explained.
    """

    def __init__(self, weights: FeatureWeights | None = None, cfg=CONFIG):
        self.weights = weights or cfg.feature_weights
        self.cfg = cfg

        # Fitted components (populated in ``fit``).
        self._tfidf: TfidfVectorizer | None = None
        self._cat_enc: OneHotEncoder | None = None
        self._brand_enc: OneHotEncoder | None = None
        self._color_enc: OneHotEncoder | None = None
        self._material_enc: OneHotEncoder | None = None
        self._price_scaler: MinMaxScaler | None = None
        self._fitted = False

    # -- internal helpers ---------------------------------------------------
    @staticmethod
    def _text_corpus(df: pd.DataFrame) -> list[str]:
        """name + description + tags -> one document per product."""
        return (
            df["name"].astype(str)
            + " "
            + df["description"].astype(str)
            + " "
            + df["tags"].map(_tags_to_text)
        ).tolist()

    @staticmethod
    def _ohe() -> OneHotEncoder:
        # handle_unknown='ignore' => unseen categories at serve time become all-zero
        return OneHotEncoder(handle_unknown="ignore", sparse_output=True)

    def _weighted(self, block: sparse.spmatrix, weight: float) -> sparse.csr_matrix:
        """L2-normalise a block row-wise, then scale by its weight."""
        block = sparse.csr_matrix(block)
        if block.shape[1] == 0:
            return block
        block = normalize(block, norm="l2", axis=1)
        return block.multiply(weight).tocsr()

    # -- public API ---------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> "FeatureBuilder":
        """Learn vocabulary, category vocab and price scale from the catalog."""
        self._tfidf = TfidfVectorizer(
            max_features=self.cfg.tfidf_max_features,
            ngram_range=(1, self.cfg.tfidf_ngram_max),
            stop_words="english",
        )
        self._tfidf.fit(self._text_corpus(df))

        self._cat_enc = self._ohe().fit(df[["category", "subcategory"]])
        self._brand_enc = self._ohe().fit(df[["brand"]])
        self._color_enc = self._ohe().fit(df[["color"]])
        self._material_enc = self._ohe().fit(df[["material"]])
        self._price_scaler = MinMaxScaler().fit(df[["price"]])

        self._fitted = True
        return self

    def transform(self, df: pd.DataFrame) -> sparse.csr_matrix:
        """Project rows into the fused, weighted feature space."""
        if not self._fitted:
            raise RuntimeError("FeatureBuilder.transform called before fit().")

        w = self.weights
        text = self._weighted(self._tfidf.transform(self._text_corpus(df)), w.text)
        cat = self._weighted(self._cat_enc.transform(df[["category", "subcategory"]]), w.category)
        brand = self._weighted(self._brand_enc.transform(df[["brand"]]), w.brand)
        color = self._weighted(self._color_enc.transform(df[["color"]]), w.color)
        material = self._weighted(self._material_enc.transform(df[["material"]]), w.material)

        price_scaled = self._price_scaler.transform(df[["price"]])  # (n, 1) in [0,1]
        price = self._weighted(sparse.csr_matrix(price_scaled), w.price)

        return sparse.hstack([text, cat, brand, color, material, price]).tocsr()

    def fit_transform(self, df: pd.DataFrame) -> FeatureMatrix:
        """Fit on the catalog and return the bundled FeatureMatrix."""
        self.fit(df)
        matrix = self.transform(df)
        id_to_row = {int(pid): i for i, pid in enumerate(df["id"])}
        row_to_id = {i: int(pid) for pid, i in id_to_row.items()}
        return FeatureMatrix(
            matrix=matrix,
            id_to_row=id_to_row,
            row_to_id=row_to_id,
            n_features=matrix.shape[1],
        )
