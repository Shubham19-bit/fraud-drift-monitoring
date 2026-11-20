import random

import numpy as np

from fraudmon.detectors import Detector
from fraudmon.seeding import lgbm_seed_params, set_global_seed


def test_set_global_seed_is_deterministic():
    rng1 = set_global_seed(3)
    a = (random.random(), np.random.rand(), rng1.random())
    rng2 = set_global_seed(3)
    b = (random.random(), np.random.rand(), rng2.random())
    assert a == b
    assert set_global_seed(4).random() != a[2]


def test_lgbm_seed_params_pin_all_seeds():
    params = lgbm_seed_params(9)
    assert {params[k] for k in ("seed", "bagging_seed", "feature_fraction_seed")} == {9}
    assert params["deterministic"] is True


def test_lgbm_with_seed_params_is_reproducible():
    import lightgbm as lgb

    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 4))
    y = (X[:, 0] + rng.normal(size=500) > 0).astype(int)
    preds = []
    for _ in range(2):
        model = lgb.LGBMClassifier(
            n_estimators=20, subsample=0.8, subsample_freq=1, verbose=-1, **lgbm_seed_params(1)
        )
        model.fit(X, y)
        preds.append(model.predict_proba(X)[:, 1])
    assert np.array_equal(preds[0], preds[1])


class _MeanShift:
    name = "mean_shift"

    def fit(self, ref_X, ref_scores, ref_y):
        self.mu = ref_X.mean(axis=0)

    def statistic(self, win_X, win_scores):
        return float(np.abs(win_X.mean(axis=0) - self.mu).max())


def test_detector_protocol_accepts_conforming_class_and_rejects_others():
    assert isinstance(_MeanShift(), Detector)
    assert not isinstance(object(), Detector)
    det = _MeanShift()
    X = np.zeros((10, 2))
    det.fit(X, np.zeros(10), None)
    assert det.statistic(X + 1.0, np.zeros(10)) == 1.0
