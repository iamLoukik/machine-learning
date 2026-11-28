import numpy as np
import pytest

from ml_basics.linear_regression import LinearRegressionGD


def test_learns_single_feature_line():
    X = np.arange(1, 6, dtype=float)
    y = 2.0 * X + 3.0

    model = LinearRegressionGD(learning_rate=0.05, n_iterations=2_000).fit(X, y)

    np.testing.assert_allclose(model.coef_, [2.0], atol=1e-5)
    assert model.intercept_ == pytest.approx(3.0, abs=1e-5)
    np.testing.assert_allclose(model.predict([6.0, 7.0]), [15.0, 17.0], atol=1e-4)


def test_learns_multiple_features():
    X = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [2.0, 1.0], [1.0, 2.0]])
    y = 4.0 + 3.0 * X[:, 0] - 2.0 * X[:, 1]

    model = LinearRegressionGD(learning_rate=0.05, n_iterations=5_000).fit(X, y)

    np.testing.assert_allclose(model.coef_, [3.0, -2.0], atol=1e-5)
    assert model.intercept_ == pytest.approx(4.0, abs=1e-5)


def test_can_fit_without_intercept():
    X = np.array([[1.0], [2.0], [3.0]])
    y = 5.0 * X[:, 0]

    model = LinearRegressionGD(learning_rate=0.05, n_iterations=1_000, fit_intercept=False).fit(X, y)

    np.testing.assert_allclose(model.coef_, [5.0], atol=1e-5)
    assert model.intercept_ == 0.0


@pytest.mark.parametrize("kwargs", [
    {"learning_rate": 0},
    {"learning_rate": -0.1},
    {"learning_rate": float("inf")},
    {"n_iterations": 0},
    {"n_iterations": 1.5},
])
def test_rejects_invalid_hyperparameters(kwargs):
    with pytest.raises(ValueError):
        LinearRegressionGD(**kwargs)


def test_predict_requires_fit():
    with pytest.raises(RuntimeError, match="Call fit"):
        LinearRegressionGD().predict([[1.0]])


def test_rejects_mismatched_sample_counts():
    with pytest.raises(ValueError, match="same number of samples"):
        LinearRegressionGD().fit([[1.0], [2.0]], [1.0])


def test_rejects_non_finite_data():
    with pytest.raises(ValueError, match="finite"):
        LinearRegressionGD().fit([[1.0], [np.nan]], [1.0, 2.0])


def test_rejects_wrong_feature_count_at_prediction():
    model = LinearRegressionGD().fit([[1.0], [2.0], [3.0]], [2.0, 4.0, 6.0])
    with pytest.raises(ValueError, match="expected 1"):
        model.predict([[1.0, 2.0]])
