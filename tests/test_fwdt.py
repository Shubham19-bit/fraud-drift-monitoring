import numpy as np
import pytest
from scipy import optimize, stats
from sklearn.linear_model import LogisticRegression

from fraudmon.data.gaussian import sample_gaussian
from fraudmon.detectors import LabelAwareDetector, build_detectors
from fraudmon.detectors.fwdt import FWDTDelayed, FWDTStatic
from fraudmon.detectors.psi import PSIDetector

K = 20
PI0 = 0.05
Z_ONE_SIDED_95 = 1.6449


def _exact_reference(mu1: float = 2.0, pi: float = PI0):
    """Scores: legit N(0,1), fraud N(mu1,1). Bin edges are exact mixture quantiles."""
    def mix_cdf(x):
        return (1 - pi) * stats.norm.cdf(x) + pi * stats.norm.cdf(x, mu1)

    edges = np.array(
        [optimize.brentq(lambda x, p=p: mix_cdf(x) - p, -10, 10) for p in np.arange(1, K) / K]
    )
    cuts = np.r_[-np.inf, edges, np.inf]
    f0 = np.diff(stats.norm.cdf(cuts))
    f1 = np.diff(stats.norm.cdf(cuts, mu1))
    return edges, f0, f1


def _draw_scores(rng, n, pi=PI0, mu1=2.0):
    y = rng.random(n) < pi
    return rng.normal(0, 1, n) + mu1 * y, y.astype(int)


def test_static_z_is_standard_normal_under_exact_reference():
    edges, f0, f1 = _exact_reference()
    det = FWDTStatic(K)
    det.set_reference(edges, f0, f1, PI0)
    rng = np.random.default_rng(0)
    z = np.array([det.z(_draw_scores(rng, 3000)[0]) for _ in range(2000)])
    assert abs(z.mean()) < 0.07
    assert 0.94 < z.std() < 1.06


def test_weights_are_normalized_and_point_toward_fraud_region():
    edges, f0, f1 = _exact_reference()
    det = FWDTStatic(K)
    det.set_reference(edges, f0, f1, PI0)
    assert np.sum(det.w**2 * det.p) == pytest.approx(1.0)
    assert np.sum(det.w * det.p) == pytest.approx(0.0, abs=1e-12)
    assert det.w[-1] > 0 > det.w[0]  # high scores are fraud-like
    assert det.var_unit == pytest.approx(1.0)


def test_one_sided_statistic_rises_when_fraud_scores_drop():
    edges, f0, f1 = _exact_reference()
    one, two = FWDTStatic(K, sided="one"), FWDTStatic(K, sided="two")
    for d in (one, two):
        d.set_reference(edges, f0, f1, PI0)
    rng = np.random.default_rng(1)
    s, y = _draw_scores(rng, 20000)
    lowered = s - 1.5 * y  # fraud mimics legitimate behaviour
    raised = s + 1.0 * y
    assert one.statistic(None, lowered) > 3
    assert one.statistic(None, raised) < 0  # wrong direction is not an alarm
    assert two.statistic(None, raised) > 3  # but the two-sided test sees it


def test_delayed_z_is_standard_normal_with_estimation_variance():
    edges, f0, f1 = _exact_reference()
    det = FWDTDelayed(K)
    det.set_reference(edges, f0, f1, PI0)
    det.n_ref_fraud = 10**12  # exact reference: no f1 estimation noise
    rng = np.random.default_rng(2)
    z = []
    for _ in range(1500):
        det.update_labels(*_draw_scores(rng, 8000))
        z.append(det.z(_draw_scores(rng, 3000)[0]))
    z = np.array(z)
    assert abs(z.mean()) < 0.08
    assert 0.92 < z.std() < 1.08


def test_delayed_requires_labelled_window():
    edges, f0, f1 = _exact_reference()
    det = FWDTDelayed(K)
    det.set_reference(edges, f0, f1, PI0)
    with pytest.raises(RuntimeError):
        det.statistic(None, np.zeros(10))
    with pytest.raises(ValueError):
        FWDTStatic(K).fit(np.zeros((5, 1)), np.zeros(5), None)


def _gaussian_setup(seed: int, pi: float = PI0, ref_n: int = 100_000):
    rng = np.random.default_rng(seed)
    Xt, yt = sample_gaussian(100_000, 0.1, rng)
    model = LogisticRegression(class_weight="balanced", max_iter=500).fit(Xt, yt)
    coef, b = model.coef_[0], model.intercept_[0]
    Xr, yr = sample_gaussian(ref_n, pi, rng)
    return rng, coef, b, Xr, yr


def test_fwdt_power_at_least_psi_power_under_fraud_only_shift():
    rng, coef, b, Xr, yr = _gaussian_setup(3)
    scores_ref = Xr @ coef + b
    fwdt, psi = FWDTStatic(K), PSIDetector(None)
    fwdt.fit(Xr, scores_ref, yr)
    psi.fit(Xr, scores_ref, yr)
    n, windows = 3000, 150

    def stats_for(m):
        out = {"fwdt": [], "psi": []}
        for _ in range(windows):
            X, _ = sample_gaussian(n, PI0, rng, m=m)
            s = X @ coef + b
            out["fwdt"].append(fwdt.statistic(X, s))
            out["psi"].append(psi.statistic(X, s))
        return {k: np.array(v) for k, v in out.items()}

    null, alt = stats_for(1.0), stats_for(0.35)
    power = {k: np.mean(alt[k] > np.quantile(null[k], 0.95)) for k in null}
    assert power["fwdt"] >= power["psi"]
    assert power["fwdt"] > 0.8


def test_delayed_fwdt_absorbs_legitimate_only_shift_but_flags_fraud_shift():
    rng, coef, b, Xr, yr = _gaussian_setup(4, ref_n=200_000)
    delayed, static2 = FWDTDelayed(K), FWDTStatic(K, sided="two")
    for d in (delayed, static2):
        d.fit(Xr, Xr @ coef + b, yr)

    def shifted(n, m=1.0):
        X, y = sample_gaussian(n, PI0, rng, m=m)
        X[y == 0, 0] += 0.9  # legitimate customers only
        X[y == 0, 3] += 0.6
        return X, y, X @ coef + b

    sims, n = 500, 3000
    alarms_delayed, alarms_static = 0, 0
    for _ in range(sims):
        _, y_recent, s_recent = shifted(20_000)
        delayed.update_labels(s_recent, y_recent)
        _, _, s = shifted(n)
        alarms_delayed += delayed.z(s) < -Z_ONE_SIDED_95  # fraud scores falling = alarm
        alarms_static += static2.statistic(None, s) > 1.96
    assert alarms_delayed / sims <= 0.07  # nominal 5%
    assert alarms_static / sims > 0.5  # static test cannot tell the shift is benign

    hits = 0
    for _ in range(200):
        _, y_recent, s_recent = shifted(20_000)
        delayed.update_labels(s_recent, y_recent)
        _, _, s = shifted(n, m=0.35)  # fraud also mimics
        hits += delayed.z(s) < -Z_ONE_SIDED_95
    assert hits / 200 > 0.8


def test_registry_builds_label_aware_detectors_and_rejects_unknown():
    dets = {d.name: d for d in build_detectors(["fwdt_delayed", "labelled", "psi_max"])}
    assert isinstance(dets["fwdt_delayed"], LabelAwareDetector)
    assert isinstance(dets["labelled"], LabelAwareDetector)
    assert not isinstance(dets["psi_max"], LabelAwareDetector)
    with pytest.raises(ValueError, match="unknown detectors"):
        build_detectors(["nope"])
