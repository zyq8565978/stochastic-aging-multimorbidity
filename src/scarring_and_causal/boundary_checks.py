"""Deterministic boundary checks with generated numbers only. No model estimation."""

from types import SimpleNamespace

import numpy as np
from scipy.special import expit

from .counterfactual_ipsi_lmtp import Logit, reg
from .physical_validation import clean_gait
from .treatment_history import SPECS, Stage


def check_edges():
    x = np.array(
        [np.nan, -1.0, np.nextafter(0.05, 0.0), 0.05, 1.0, 3.0, np.nextafter(3.0, 4.0), np.inf]
    )
    y = clean_gait(x)
    assert np.array_equal(
        y, np.array([np.nan, np.nan, np.nan, 0.05, 1.0, 3.0, np.nan, np.nan]), equal_nan=True
    )
    # Finite differences of the exact feature map, by all four prev/strat combinations.
    jump = 0.0
    for _, mx, cut, _ in SPECS.values():
        dummy = SimpleNamespace(mx=mx, cells=np.arange(4))
        left = Stage.basis(dummy, np.full(4, np.nextafter(float(cut), 0.0)))
        right = Stage.basis(dummy, np.full(4, np.nextafter(float(cut), float(mx))))
        jump = max(jump, float(np.max(abs(left - right))))
    assert jump < 1.0e-12
    # Validate symmetric BLAS updates for nonnegative bootstrap multiplicities.
    rng = np.random.default_rng(11)
    X = np.column_stack([np.ones(160), rng.normal(size=(160, 12))])
    Y = rng.normal(size=(160, 6))
    w = rng.integers(0, 4, 160).astype(float)
    exact = np.linalg.solve(
        X.T @ (w[:, None] * X) + np.diag([0] + [0.20] * 12), X.T @ (w[:, None] * Y)
    )
    discrepancy = float(np.max(abs(reg(X, Y, w) - exact)))
    assert discrepancy < 1.0e-12
    model = Logit(X, expit(Y[:, 0]))
    fit = model(w, shift=X)
    assert np.max(abs(fit[:, 0] - fit[:, 1])) < 1.0e-12
    return dict(
        gait_inclusive=True,
        score_basis_max_adjacent_float_jump=jump,
        synthetic_ridge_max_difference=discrepancy,
        unchanged_logistic_prediction_verified=True,
    )
