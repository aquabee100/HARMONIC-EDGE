from __future__ import annotations

import numpy as np
import pytest

from harmonic_coop.statistics import (
    bootstrap_paired_difference,
    bootstrap_paired_relative,
    paired_relative_values,
)


def test_relative_estimator_is_mean_of_per_pair_changes_not_ratio_of_means():
    proposed = np.array([8.0, 18.0, 27.0])
    baseline = np.array([10.0, 20.0, 30.0])
    point, lo, hi = bootstrap_paired_relative(
        proposed, baseline, n_boot=5_000, seed=17
    )
    expected = np.mean((proposed - baseline) / np.abs(baseline))
    ratio_of_means = (proposed.mean() - baseline.mean()) / baseline.mean()
    assert point == pytest.approx(expected)
    assert point != pytest.approx(ratio_of_means)
    assert lo <= point <= hi


def test_relative_estimator_rejects_zero_baseline():
    with pytest.raises(ValueError, match="zero baseline"):
        paired_relative_values([0.0, 1.0], [0.0, 2.0])


def test_difference_estimator_handles_zero_baselines():
    point, lo, hi = bootstrap_paired_difference(
        [0.0, 0.2, 0.1], [0.0, 0.3, 0.1], n_boot=5_000, seed=19
    )
    assert point == pytest.approx(-1.0 / 30.0)
    assert lo <= point <= hi
