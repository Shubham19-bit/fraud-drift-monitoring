import numpy as np
import pytest
from scipy import stats

from fraudmon.detectors.alert_rate import AlertRateDetector
from fraudmon.detectors.ks import KSDetector
from fraudmon.detectors.psi import PSIDetector, bin_counts, psi, quantile_edges


def test_psi_zero_for_identical_and_matches_chi_square_for_small_shift():
    p = np.full(10, 0.1)
    assert psi(p, p) == 0.0
    q = p + np.array([0.004, -0.004] * 5)
    approx = np.sum((q - p) ** 2 / p)
    assert psi(p, q) == pytest.approx(approx, rel=0.02)


def test_psi_detector_handles_empty_bins_with_pseudocount():
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(5000, 1))
    det = PSIDetector(0)
    det.fit(ref, np.zeros(5000), None)
    far = np.full((50, 1), 100.0)  # every point in the last bin; others empty
    assert np.isfinite(det.statistic(far, np.zeros(50))) and det.statistic(far, np.zeros(50)) > 1


def test_psi_max_equals_max_of_single_feature_psis():
    rng = np.random.default_rng(1)
    ref = rng.normal(size=(20000, 3))
    win = rng.normal(loc=[0.0, 0.3, 0.0], size=(2000, 3))
    singles = []
    for j in range(3):
        d = PSIDetector(j)
        d.fit(ref, np.zeros(len(ref)), None)
        singles.append(d.statistic(win, np.zeros(len(win))))
    dmax = PSIDetector(None)
    dmax.fit(ref, np.zeros(len(ref)), None)
    assert dmax.statistic(win, np.zeros(len(win))) == pytest.approx(max(singles))
    assert int(np.argmax(singles)) == 1


def test_psi_null_mean_matches_chi_square_theory():
    """E[PSI] ~ (B-1)(1/n + 1/N) when the reference is also resampled (docs/theory.md, step 4)."""
    B, n, N, reps = 10, 1000, 4000, 1500
    rng = np.random.default_rng(2)
    vals = []
    for _ in range(reps):
        ref = rng.normal(size=N)
        win = rng.normal(size=n)
        det = PSIDetector(0, B)
        det.fit(ref[:, None], np.zeros(N), None)
        vals.append(det.statistic(win[:, None], np.zeros(n)))
    theory = (B - 1) * (1 / n + 1 / N)
    assert np.mean(vals) == pytest.approx(theory, rel=0.06)


def test_quantile_edges_and_counts_are_balanced():
    x = np.random.default_rng(3).normal(size=100_000)
    counts = bin_counts(x, quantile_edges(x, 10))
    assert len(counts) == 10 and counts.min() > 9_500 and counts.max() < 10_500


def test_ks_detector_matches_scipy_two_sample_statistic():
    rng = np.random.default_rng(4)
    ref = rng.normal(size=(30_000, 1))
    win = rng.normal(loc=0.2, size=(3000, 1))
    det = KSDetector(0)
    det.fit(ref, np.zeros(len(ref)), None)
    expected = stats.ks_2samp(win[:, 0], ref[:, 0]).statistic
    assert det.statistic(win, np.zeros(len(win))) == pytest.approx(expected, abs=0.002)


def test_alert_rate_null_z_is_standard_normal_and_needs_labels():
    rng = np.random.default_rng(5)
    scores = rng.normal(size=200_000)
    y = np.zeros(len(scores), dtype=int)
    det = AlertRateDetector(0.05)
    with pytest.raises(ValueError):
        det.fit(np.zeros((len(scores), 1)), scores, None)
    det.fit(np.zeros((len(scores), 1)), scores, y)
    assert det.rate == pytest.approx(0.05, abs=0.002)
    n = 2000
    # signed statistic is not exposed; check |z| has the half-normal mean sqrt(2/pi)
    zs = [det.statistic(None, rng.normal(size=n)) for _ in range(1500)]
    assert np.mean(zs) == pytest.approx(np.sqrt(2 / np.pi), abs=0.05)
    assert det.statistic(None, rng.normal(loc=1.0, size=n)) > 5
