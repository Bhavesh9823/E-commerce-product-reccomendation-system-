"""
Central configuration for the E-Commerce Product Recommendation System.

Every tunable knob lives here so it can be explained and defended:
- feature attribute weights (how much each signal contributes to similarity)
- default top-k
- file paths
- the relevance-labelling rules used to build the ground-truth set

Keeping configuration in one typed dataclass (instead of scattering magic
numbers) is a deliberate design choice: it makes the system's behaviour
reproducible and makes "why did you pick this weight?" answerable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
# Project root = the directory that contains src/, data/, templates/.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
PRODUCTS_CSV = DATA_DIR / "products.csv"
RELEVANCE_CSV = DATA_DIR / "relevance_labels.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"  # cached embeddings / indexes


@dataclass(frozen=True)
class FeatureWeights:
    """
    Relative importance of each feature block in the combined similarity space.

    These are multiplied onto the (L2-normalised) sub-vectors before they are
    concatenated, so a higher weight makes that signal dominate cosine
    similarity. Defaults below were tuned on the labelled query set (see
    README "Weight tuning"): text carries the most semantic signal, category
    structure is a strong prior, brand/colour/material are weaker tie-breakers,
    and price is a soft numeric nudge.
    """

    text: float = 1.0          # TF-IDF over name + description + tags
    category: float = 0.6      # one-hot category + subcategory
    brand: float = 0.25        # one-hot brand
    color: float = 0.15        # one-hot color
    material: float = 0.15     # one-hot material
    price: float = 0.20        # min-max scaled price (1-D)


@dataclass(frozen=True)
class HybridWeights:
    """
    Extra non-feature signals blended on top of content similarity by the
    HybridRecommender (variant B in the A/B comparison).

    These act on the *final* score rather than inside the feature vector, which
    lets us inject business logic (price proximity, same-brand affinity) that is
    awkward to express as a static vector.
    """

    content: float = 0.80          # base cosine similarity weight
    price_proximity: float = 0.12  # reward similar price points
    brand_match: float = 0.08      # reward same-brand items


@dataclass(frozen=True)
class Config:
    """Top-level configuration object passed around the system."""

    default_k: int = 10
    random_seed: int = 42
    n_products: int = 5200          # synthetic catalog size (>5,000 as required)
    n_query_labels: int = 200       # number of labelled query products

    feature_weights: FeatureWeights = field(default_factory=FeatureWeights)
    hybrid_weights: HybridWeights = field(default_factory=HybridWeights)

    # TF-IDF settings
    tfidf_max_features: int = 4000
    tfidf_ngram_max: int = 2

    # Ground-truth labelling rules (documented in README).
    # A catalog product is "relevant" to a query product when ALL hold:
    #   * same subcategory
    #   * at least `min_shared_tags` overlapping tags
    #   * price within +/- `price_band` fraction of the query price
    min_shared_tags: int = 1
    price_band: float = 0.35  # +/-35% price window

    # Embedding model for semantic retrieval.
    embedding_model_name: str = "all-MiniLM-L6-v2"


# Single shared instance imported across the codebase.
CONFIG = Config()
