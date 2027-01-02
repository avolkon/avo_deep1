"""Тесты моделей на синтетических данных."""

import numpy as np

from avo_deep1.models import train_logistic, train_mlp


def _synthetic(n=200, dim=20, seed=42):
    rng = np.random.RandomState(seed)
    X = rng.randn(n, dim).astype(np.float32)
    y = (X[:, 0] + rng.randn(n) * 0.5 > 0).astype(np.int64)
    split = int(n * 0.7)
    return X[:split], y[:split], X[split:], y[split:]


def test_logistic_runs():
    Xtr, ytr, Xva, yva = _synthetic()
    res = train_logistic(Xtr, ytr, Xva, yva, seed=42)
    assert "macro_f1" in res.val_metrics


def test_mlp_runs():
    Xtr, ytr, Xva, yva = _synthetic()
    res = train_mlp(Xtr, ytr, Xva, yva, "A", seed=42)
    assert res.n_params is not None
    assert res.val_metrics["accuracy"] >= 0