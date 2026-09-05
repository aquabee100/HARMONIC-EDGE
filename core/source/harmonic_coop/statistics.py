"""Paired-effect estimators used by the HARMONIC-COOP release.

The release reports continuous outcomes as the arithmetic mean of paired,
per-seed relative changes.  Binary/rate outcomes such as deadline-miss rate
are reported as paired absolute differences, normally converted to percentage
points by the calling analysis script.
"""
from __future__ import annotations

from typing import Iterable

import numpy as np


ArrayLike = Iterable[float] | np.ndarray


def _paired_arrays(a: ArrayLike, b: ArrayLike) -> tuple[np.ndarray, np.ndarray]:
    av = np.asarray(a, dtype=float)
    bv = np.asarray(b, dtype=float)
    if av.ndim != 1 or bv.ndim != 1:
        raise ValueError("paired estimators require one-dimensional arrays")
    if av.shape != bv.shape:
        raise ValueError("paired arrays must have identical shape")
    if av.size == 0:
        raise ValueError("paired arrays must be non-empty")
    if not (np.isfinite(av).all() and np.isfinite(bv).all()):
        raise ValueError("paired arrays must contain only finite values")
    return av, bv


def paired_relative_values(
    a: ArrayLike,
    b: ArrayLike,
    *,
    denominator_epsilon: float = 1e-12,
) -> np.ndarray:
    """Return per-pair relative changes ``(a_i-b_i)/abs(b_i)``.

    This estimator is deliberately undefined when a baseline value is zero;
    such outcomes must be analysed using paired absolute differences instead.
    """
    av, bv = _paired_arrays(a, b)
    if np.any(np.abs(bv) <= denominator_epsilon):
        raise ValueError(
            "per-pair relative change is undefined for a zero baseline; "
            "use paired absolute differences for this metric"
        )
    return (av - bv) / np.abs(bv)


def paired_difference_values(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """Return paired absolute differences ``a_i-b_i``."""
    av, bv = _paired_arrays(a, b)
    return av - bv


def bootstrap_mean(
    values: ArrayLike,
    *,
    n_boot: int = 20_000,
    seed: int = 20260722,
) -> tuple[float, float, float]:
    """Mean and paired-bootstrap percentile interval for precomputed effects."""
    x = np.asarray(values, dtype=float)
    if x.ndim != 1 or x.size == 0 or not np.isfinite(x).all():
        raise ValueError("bootstrap values must be a non-empty finite vector")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, x.size, size=(n_boot, x.size))
    boot = x[indices].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return float(x.mean()), float(lo), float(hi)


def bootstrap_paired_relative(
    a: ArrayLike,
    b: ArrayLike,
    *,
    n_boot: int = 20_000,
    seed: int = 20260722,
    denominator_epsilon: float = 1e-12,
) -> tuple[float, float, float]:
    """Mean per-pair relative change and paired-bootstrap interval."""
    effects = paired_relative_values(
        a, b, denominator_epsilon=denominator_epsilon
    )
    return bootstrap_mean(effects, n_boot=n_boot, seed=seed)


def bootstrap_paired_difference(
    a: ArrayLike,
    b: ArrayLike,
    *,
    n_boot: int = 20_000,
    seed: int = 20260722,
) -> tuple[float, float, float]:
    """Mean paired absolute difference and paired-bootstrap interval."""
    return bootstrap_mean(
        paired_difference_values(a, b), n_boot=n_boot, seed=seed
    )
