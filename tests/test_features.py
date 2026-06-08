"""Feature engineering tests: shapes, fit/transform contract, weighting."""

from __future__ import annotations

import numpy as np
import pytest

from src.config import FeatureWeights
from src.features import FeatureBuilder


def test_fit_transform_shapes(tiny_catalog):
    fb = FeatureBuilder()
    fm = fb.fit_transform(tiny_catalog)
    # one row per product
    assert fm.matrix.shape[0] == len(tiny_catalog)
    assert fm.n_features == fm.matrix.shape[1]
    # id<->row maps are consistent and bijective
    assert set(fm.id_to_row.keys()) == set(tiny_catalog["id"])
    assert all(fm.row_to_id[fm.id_to_row[i]] == i for i in tiny_catalog["id"])


def test_transform_before_fit_raises(tiny_catalog):
    fb = FeatureBuilder()
    with pytest.raises(RuntimeError):
        fb.transform(tiny_catalog)


def test_weights_change_representation(tiny_catalog):
    """Zeroing the price weight should change the fused matrix (sanity on knobs)."""
    base = FeatureBuilder(weights=FeatureWeights()).fit_transform(tiny_catalog).matrix
    no_price = FeatureBuilder(
        weights=FeatureWeights(price=0.0)
    ).fit_transform(tiny_catalog).matrix
    # Same shape, but different values somewhere.
    assert base.shape == no_price.shape
    assert (base != no_price).nnz > 0


def test_rows_are_finite(tiny_catalog):
    fm = FeatureBuilder().fit_transform(tiny_catalog)
    dense = fm.matrix.toarray()
    assert np.all(np.isfinite(dense))
