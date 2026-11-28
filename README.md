# Machine Learning — From First Principles

A learning-oriented collection of machine-learning algorithms implemented in Python, with an emphasis on understanding the mathematics, writing readable code, and testing behavior.

The goal is to build each method from its objective function and update rule rather than treating a library call as a black box.

## Current implementations

| Topic | Implementation | Notes |
|---|---|---|
| Supervised learning | `LinearRegressionGD` | Batch gradient descent, optional intercept, single- and multi-feature inputs |

## Linear regression with gradient descent

For a feature matrix \(X\), target vector \(y\), coefficient vector \(w\), and intercept \(b\), the model predicts

\[
\hat{y} = Xw + b.
\]

It minimizes mean squared error,

\[
J(w,b) = \frac{1}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i)^2,
\]

using the batch-gradient updates

\[
w \leftarrow w - \alpha\frac{2}{n}X^T(\hat{y}-y),
\qquad
b \leftarrow b - \alpha\frac{2}{n}\sum_{i=1}^{n}(\hat{y}_i-y_i),
\]

where \(\alpha\) is the learning rate.

### Install

```bash
python -m venv .venv
# Activate the environment, then:
python -m pip install -e ".[dev]"
```

### Example

```python
import numpy as np
from ml_basics import LinearRegressionGD

X = np.array([1, 2, 3, 4, 5], dtype=float)
y = 2 * X + 3

model = LinearRegressionGD(learning_rate=0.05, n_iterations=2_000)
model.fit(X, y)

print(model.coef_)       # approximately [2.]
print(model.intercept_)  # approximately 3.0
print(model.predict([6, 7]))
```

### Run tests

```bash
python -m pytest -q
```

## Design principles

- Explain the objective function and update rule alongside each implementation.
- Validate input shapes and reject non-finite values explicitly.
- Keep implementations small enough to inspect and reason about.
- Add tests for ordinary cases, edge cases, and invalid input.
- Prefer NumPy for numerical arrays; avoid unnecessary frameworks for foundational algorithms.

## Roadmap

- [x] Linear regression with batch gradient descent
- [ ] Linear regression with the normal equation
- [ ] Logistic regression
- [ ] k-nearest neighbours
- [ ] k-means clustering
- [ ] Principal component analysis
- [ ] Small, reproducible examples and visual explanations

## Contributing

Suggestions, bug reports, mathematical corrections, and tested implementations are welcome. For a proposed algorithm, include:

1. The mathematical objective or decision rule.
2. A small, reproducible example.
3. Tests covering normal and edge cases.
4. A short explanation of complexity and limitations.

Please open an issue before a large change so the scope can be discussed.

This repository is educational: implementations are intended to make the underlying ideas transparent, not to replace optimized production libraries.
