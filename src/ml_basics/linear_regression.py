"""A small, dependency-light linear regression implementation using gradient descent."""

from __future__ import annotations

import numpy as np


class LinearRegressionGD:
    """Fit a linear model with batch gradient descent.

    Parameters
    ---------
    learning_rate:
        Positive step size used by gradient descent.
    n_iterations:
        Number of full-batch gradient updates.
    fit_intercept:
        Whether to learn a constant bias term.
    """

    def __init__(
        self,
        learning_rate: float = 0.01,
        n_iterations: int = 1_000,
        fit_intercept: bool = True,
    ) -> None:
        if not np.isfinite(learning_rate) or learning_rate <= 0:
            raise ValueError("learning_rate must be a finite positive number")
        if not isinstance(n_iterations, int) or isinstance(n_iterations, bool) or n_iterations <= 0:
            raise ValueError("n_iterations must be a positive integer")
        if not isinstance(fit_intercept, bool):
            raise TypeError("fit_intercept must be a bool")

        self.learning_rate = float(learning_rate)
        self.n_iterations = n_iterations
        self.fit_intercept = fit_intercept
        self.coef_: np.ndarray | None = None
        self.intercept_: float | None = None
        self.loss_history_: list[float] = []
        self.n_features_in_: int | None = None

    @staticmethod
    def _as_feature_matrix(X: np.ndarray) -> np.ndarray:
        values = np.asarray(X, dtype=float)
        if values.ndim == 1:
            values = values.reshape(-1, 1)
        if values.ndim != 2:
            raise ValueError("X must be a one- or two-dimensional array")
        if values.shape[0] == 0 or values.shape[1] == 0:
            raise ValueError("X must contain at least one sample and one feature")
        if not np.isfinite(values).all():
            raise ValueError("X must contain only finite values")
        return values

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LinearRegressionGD":
        """Estimate coefficients from a feature matrix and target vector."""
        features = self._as_feature_matrix(X)
        targets = np.asarray(y, dtype=float)
        if targets.ndim != 1:
            targets = targets.reshape(-1)
        if targets.shape[0] != features.shape[0]:
            raise ValueError("X and y must contain the same number of samples")
        if not np.isfinite(targets).all():
            raise ValueError("y must contain only finite values")

        self.n_features_in_ = features.shape[1]
        design = (
            np.column_stack((np.ones(features.shape[0]), features))
            if self.fit_intercept
            else features
        )
        parameters = np.zeros(design.shape[1], dtype=float)
        self.loss_history_ = []

        for _ in range(self.n_iterations):
            errors = design @ parameters - targets
            gradient = (2.0 / features.shape[0]) * (design.T @ errors)
            parameters -= self.learning_rate * gradient
            residuals = design @ parameters - targets
            self.loss_history_.append(float(np.mean(residuals**2)))

        if self.fit_intercept:
            self.intercept_ = float(parameters[0])
            self.coef_ = parameters[1:].copy()
        else:
            self.intercept_ = 0.0
            self.coef_ = parameters.copy()
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predict target values for one or more samples."""
        if self.coef_ is None or self.intercept_ is None or self.n_features_in_ is None:
            raise RuntimeError("Call fit before predict")

        features = self._as_feature_matrix(X)
        if features.shape[1] != self.n_features_in_:
            raise ValueError(
                f"X has {features.shape[1]} features; expected {self.n_features_in_}"
            )
        return features @ self.coef_ + self.intercept_
