import numpy as np
import pytest

from fraudmon.detectors.c2st import C2STDetector
from fraudmon.detectors.ks import BBSDKSDetector, KSBonferroniDetector, KSDetector
from fraudmon.detectors.labelled import LabelledRecallDetector
from fraudmon.detectors.mmd import MMDDetector


@pytest.fixture(scope="module")
def ref():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(20_000, 4))
    return X, X[:, 0] + 0.5 * rng.normal(size=20_000)


def _win(rng, n, shift=(0, 0, 0, 0)):
    X = rng.normal(size=(n, 4)) + np.array(shift)
    return X, X[:, 0] + 0.5 * rng.normal(size=n)


def test_bbsd_is_ks_on_scores(ref):
    X, s = ref
    rng = np.random.default_rng(1)
    wX, ws = _win(rng, 2000)
    bbsd = BBSDKSDetector()
    bbsd.fit(X, s, None)
    ks = KSDetector(0)
    ks.fit(s[:, None], s, None)
    assert bbsd.statistic(wX, ws) == pytest.approx(ks.statistic(ws[:, None], ws))
    assert bbsd.statistic(*_win(rng, 2000, (1, 0, 0, 0))) > 3 * bbsd.statistic(wX, ws)


def test_ks_bonferroni_flags_a_single_shifted_feature(ref):
    X, s = ref
    det = KSBonferroniDetector()
    det.fit(X, s, None)
    rng = np.random.default_rng(2)
    null = [det.statistic(*_win(rng, 1500)) for _ in range(30)]
    shifted = det.statistic(*_win(rng, 1500, (0, 0, 0.3, 0)))
    assert np.mean(null) < 3 and shifted > 3 * np.mean(null) + 5


def test_mmd_null_near_zero_and_grows_with_shift(ref):
    X, s = ref
    det = MMDDetector(max_samples=800, seed=0)
    det.fit(X, s, None)
    rng = np.random.default_rng(3)
    null = np.array([det.statistic(*_win(rng, 1500)) for _ in range(20)])
    assert abs(null.mean()) < 3 * null.std(ddof=1) / np.sqrt(20) + 1e-3  # unbiased: mean ~ 0
    small = det.statistic(*_win(rng, 1500, (0.3, 0, 0, 0)))
    big = det.statistic(*_win(rng, 1500, (1.0, 0, 0, 0)))
    assert big > small > null.max()


def test_mmd_is_deterministic_given_seed(ref):
    X, s = ref
    rng = np.random.default_rng(4)
    w = _win(rng, 1000, (0.2, 0, 0, 0))
    values = []
    for _ in range(2):
        det = MMDDetector(max_samples=500, seed=7)
        det.fit(X, s, None)
        values.append(det.statistic(*w))
    assert values[0] == values[1]


def test_c2st_separates_shift_not_null(ref):
    X, s = ref
    det = C2STDetector(max_samples=800, seed=0)
    det.fit(X, s, None)
    rng = np.random.default_rng(5)
    null = np.mean([det.statistic(*_win(rng, 1500)) for _ in range(4)])
    shifted = det.statistic(*_win(rng, 1500, (1.0, 0, 0, 0)))
    assert abs(null) < 0.05 and shifted > 0.15


def test_labelled_recall_drop_z():
    rng = np.random.default_rng(6)
    scores = np.r_[rng.normal(0, 1, 50_000), rng.normal(2, 1, 5_000)]
    y = np.r_[np.zeros(50_000), np.ones(5_000)].astype(int)
    det = LabelledRecallDetector(0.05)
    with pytest.raises(RuntimeError):
        det.statistic(None, None)
    det.fit(None, scores, y)
    n1 = 800
    same = np.r_[rng.normal(0, 1, 5000), rng.normal(2, 1, n1)]
    dropped = np.r_[rng.normal(0, 1, 5000), rng.normal(0.7, 1, n1)]
    y_w = np.r_[np.zeros(5000), np.ones(n1)].astype(int)
    det.update_labels(same, y_w)
    assert abs(det.statistic(None, same)) < 3.5
    det.update_labels(dropped, y_w)
    assert det.statistic(None, dropped) > 8
    det.update_labels(same[:5000], np.zeros(5000, dtype=int))  # no fraud labelled yet
    assert det.statistic(None, same) == 0.0


def test_ks_exact_with_ties_and_atoms():
    """Regression: a dominant atom (e.g. a -1 sentinel) must not inflate D for a null window."""
    from scipy import stats

    from fraudmon.detectors.ks import ks_to_reference, neg_log_kolmogorov_p

    rng = np.random.default_rng(0)

    def draw(n):
        x = rng.integers(0, 6, n).astype(float)
        x[rng.random(n) < 0.7] = -1.0  # 70% atom at -1
        return x

    ref, win = draw(50_000), draw(5_000)
    expected = stats.ks_2samp(win, ref).statistic
    assert ks_to_reference(win, np.sort(ref)) == pytest.approx(expected, abs=2e-3)
    assert ks_to_reference(win, np.sort(ref)) < 0.05  # null: small, not ~0.7
    shifted = win.copy()
    shifted[shifted == -1.0] = 0.0
    assert ks_to_reference(shifted, np.sort(ref)) == pytest.approx(
        stats.ks_2samp(shifted, ref).statistic, abs=2e-3
    )
    t = np.array([0.5, 3.0, 20.0, 60.0])
    out = neg_log_kolmogorov_p(t)
    assert np.all(np.isfinite(out)) and np.all(np.diff(out) > 0)
    assert out[2] == pytest.approx(2 * 400 - np.log(2), rel=1e-6)


def test_ks_bonferroni_on_discrete_features_null_is_small_shift_is_large():
    rng = np.random.default_rng(1)

    def draw(n):
        X = rng.integers(0, 4, (n, 3)).astype(float)
        X[rng.random(n) < 0.7, 0] = -1.0
        return X

    ref = draw(30_000)
    det = KSBonferroniDetector()
    det.fit(ref, np.zeros(len(ref)), None)
    null = [det.statistic(draw(3000), None) for _ in range(20)]
    assert max(null) < 6  # without the fix this saturated at ~690
    shifted = draw(3000)
    shifted[:, 2] += 1.0
    assert det.statistic(shifted, None) > 50
