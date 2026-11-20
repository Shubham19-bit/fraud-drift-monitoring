import numpy as np

from fraudmon.data.gaussian import FEATURES, feature_marginals, sample_gaussian


def test_shapes_and_prevalence():
    X, y = sample_gaussian(200_000, 0.05, np.random.default_rng(0))
    assert X.shape == (200_000, 7) and y.shape == (200_000,)
    assert abs(y.mean() - 0.05) < 0.002


def test_class_means_and_variances_match_marginals():
    X, y = sample_gaussian(400_000, 0.5, np.random.default_rng(1))
    for j in range(7):
        mu0, mu1, sd = feature_marginals(j)
        assert abs(X[y == 0, j].mean() - mu0) < 0.01
        assert abs(X[y == 1, j].mean() - mu1) < 0.01
        assert abs(X[:, j].std() - np.sqrt(sd**2 + (mu1 / 2) ** 2)) < 0.02


def test_mimicry_scales_only_x1_to_x4_fraud_offsets():
    X, y = sample_gaussian(400_000, 0.5, np.random.default_rng(2), m=0.35)
    for j, spec in enumerate(FEATURES):
        expected = spec.fraud * (0.35 if spec.mimic else 1.0)
        assert abs(X[y == 1, j].mean() - expected) < 0.01
        assert abs(X[y == 0, j].mean()) < 0.01


def test_benign_shift_moves_x1_and_x4_for_both_classes():
    rng = np.random.default_rng(3)
    X, y = sample_gaussian(400_000, 0.5, rng, benign=True)
    assert abs(X[y == 0, 0].mean() - 0.90) < 0.01
    assert abs(X[y == 1, 3].mean() - (1.15 + 0.60)) < 0.01
    assert abs(X[y == 0, 1].mean()) < 0.01  # untouched feature


def test_same_seed_same_sample():
    a = sample_gaussian(100, 0.1, np.random.default_rng(5))
    b = sample_gaussian(100, 0.1, np.random.default_rng(5))
    assert np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1])
