"""
Semantic retrieval -- the AI core.

What it does
------------
Embeds every product (name + description + tags) into a dense vector with a
pre-trained sentence-transformer (``all-MiniLM-L6-v2``, 384-dim), indexes those
vectors in FAISS, and answers free-text queries like
"comfortable waterproof hiking gear" by embedding the query and retrieving the
nearest products by cosine similarity.

Why embeddings (and the trade-off)
----------------------------------
We use a *pre-trained* bi-encoder with no task-specific training:

  + No labelled training data or GPU training loop required.
  + Generalises to unseen, natural-language queries that never appear in the
    catalog ("gift for someone who loves cozy reading nights").
  + Captures semantic similarity TF-IDF misses ("noise-cancelling" ~ "blocks
    out sound") because the model was trained on large text corpora.
  - You pay vector-store + inference cost at serve time, and the generic model
    is not tuned to *this* catalog's notion of relevance.

The alternative -- fine-tuning (or training a two-tower model on click data) --
could squeeze out higher in-domain accuracy but needs labelled
query→product interactions, training infrastructure, and ongoing retraining as
the catalog drifts. For a cold-start catalog with no interaction logs,
pre-trained embedding retrieval is the pragmatic, honest choice. See README for
the full discussion.

Robustness
----------
If ``sentence-transformers``/``faiss`` are unavailable, the module falls back to
a deterministic TF-IDF + Truncated-SVD "embedding" and a NumPy brute-force
index exposing the same interface, so the rest of the system still runs. The
fallback is clearly inferior semantically and is flagged in ``backend``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import CONFIG

# Optional heavy deps -- import lazily / defensively.
try:
    from sentence_transformers import SentenceTransformer
    import faiss  # type: ignore

    _HAS_NEURAL = True
except Exception:  # pragma: no cover - depends on environment
    _HAS_NEURAL = False


@dataclass
class SemanticHit:
    product_id: int
    score: float  # cosine similarity in [-1, 1]


def _semantic_text(df: pd.DataFrame) -> list[str]:
    """Document used for embedding: name + description + readable tags."""
    tags = df["tags"].astype(str).str.replace("|", " ", regex=False)
    return (df["name"].astype(str) + ". " + df["description"].astype(str) + " " + tags).tolist()


class SemanticRecommender:
    """
    Free-text -> top-k product retrieval via dense embeddings + FAISS.

    Usage::

        sem = SemanticRecommender().fit(catalog_df)
        sem.search("comfortable waterproof hiking gear", k=5)
    """

    def __init__(self, cfg=CONFIG):
        self.cfg = cfg
        self.df: pd.DataFrame | None = None
        self._model = None
        self._index = None
        self._embeddings: np.ndarray | None = None
        self._ids: np.ndarray | None = None
        self.backend: str = "uninitialised"
        self._svd = None
        self._tfidf = None

    # -- fitting ------------------------------------------------------------
    def fit(self, df: pd.DataFrame) -> "SemanticRecommender":
        self.df = df.reset_index(drop=True)
        self._ids = self.df["id"].to_numpy()
        docs = _semantic_text(self.df)

        if _HAS_NEURAL:
            self._fit_neural(docs)
        else:
            self._fit_fallback(docs)
        return self

    def _fit_neural(self, docs: list[str]) -> None:
        self.backend = f"sentence-transformers:{self.cfg.embedding_model_name}+faiss"
        self._model = SentenceTransformer(self.cfg.embedding_model_name)
        emb = self._model.encode(
            docs, batch_size=64, show_progress_bar=False, normalize_embeddings=True
        ).astype("float32")
        self._embeddings = emb
        dim = emb.shape[1]
        # Inner product on L2-normalised vectors == cosine similarity.
        self._index = faiss.IndexFlatIP(dim)
        self._index.add(emb)

    def _fit_fallback(self, docs: list[str]) -> None:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        from sklearn.preprocessing import normalize

        self.backend = "fallback:tfidf+svd+numpy"
        self._tfidf = TfidfVectorizer(max_features=8000, ngram_range=(1, 2), stop_words="english")
        X = self._tfidf.fit_transform(docs)
        dim = min(256, X.shape[1] - 1)
        self._svd = TruncatedSVD(n_components=dim, random_state=self.cfg.random_seed)
        emb = self._svd.fit_transform(X)
        self._embeddings = normalize(emb).astype("float32")

    def _embed_query(self, query: str) -> np.ndarray:
        if _HAS_NEURAL:
            q = self._model.encode([query], normalize_embeddings=True).astype("float32")
            return q
        from sklearn.preprocessing import normalize

        q = self._svd.transform(self._tfidf.transform([query]))
        return normalize(q).astype("float32")

    # -- search -------------------------------------------------------------
    def search(self, query: str, k: int | None = None) -> list[SemanticHit]:
        """Return the top-k products most semantically similar to ``query``."""
        if self._embeddings is None:
            raise RuntimeError("search() called before fit().")
        if not query or not query.strip():
            return []
        k = k or self.cfg.default_k
        k = min(k, len(self._ids))
        q = self._embed_query(query)

        if _HAS_NEURAL:
            scores, idx = self._index.search(q, k)
            scores, idx = scores[0], idx[0]
        else:
            sims = (self._embeddings @ q[0])
            idx = np.argpartition(-sims, k - 1)[:k]
            idx = idx[np.argsort(-sims[idx])]
            scores = sims[idx]

        return [
            SemanticHit(product_id=int(self._ids[i]), score=float(s))
            for i, s in zip(idx, scores)
        ]

    def similar_to_product(self, product_id: int, k: int | None = None) -> list[SemanticHit]:
        """Item->item semantic neighbours using the product's own embedding."""
        if self.df is None:
            raise RuntimeError("fit() must be called first.")
        row = int(np.where(self._ids == product_id)[0][0])
        k = (k or self.cfg.default_k)
        q = self._embeddings[row : row + 1]
        sims = self._embeddings @ q[0]
        sims[row] = -np.inf
        kk = min(k, len(self._ids) - 1)
        idx = np.argpartition(-sims, kk)[:kk]
        idx = idx[np.argsort(-sims[idx])]
        return [SemanticHit(int(self._ids[i]), float(sims[i])) for i in idx]
