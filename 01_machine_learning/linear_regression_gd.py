"""Linear Regression via Batch Gradient Descent from first principles."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class LinearRegressionGD:
    """Simple univariate/multivariate linear regression trained by gradient descent."""

    learning_rate: float = 0.05
    epochs: int = 1000
    weights: list[float] | None = None
    bias: float = 0.0

    def fit(self, features: list[list[float]], targets: list[float]) -> list[float]:
        """Fit model parameters and return MSE history per epoch."""
        if not features or len(features) != len(targets):
            raise ValueError("Features and targets must be non-empty and aligned.")

        n_samples = len(features)
        n_features = len(features[0])
        self.weights = [0.0] * n_features
        self.bias = 0.0
        mse_history: list[float] = []

        for _ in range(self.epochs):
            dw = [0.0] * n_features
            db = 0.0
            total_sq_error = 0.0

            for x_row, y_true in zip(features, targets):
                y_pred = sum(w * x for w, x in zip(self.weights, x_row)) + self.bias
                error = y_pred - y_true
                total_sq_error += error * error
                for j in range(n_features):
                    dw[j] += error * x_row[j]
                db += error

            for j in range(n_features):
                self.weights[j] -= self.learning_rate * (2.0 / n_samples) * dw[j]
            self.bias -= self.learning_rate * (2.0 / n_samples) * db
            mse_history.append(total_sq_error / n_samples)

        return mse_history

    def predict(self, features: list[list[float]]) -> list[float]:
        """Predict target values for input feature rows."""
        if self.weights is None:
            raise RuntimeError("Model must be fitted before calling predict().")
        return [
            sum(w * x for w, x in zip(self.weights, row)) + self.bias
            for row in features
        ]

    def r2_score(self, features: list[list[float]], targets: list[float]) -> float:
        """Compute coefficient of determination R^2."""
        preds = self.predict(features)
        mean_y = sum(targets) / len(targets)
        ss_res = sum((y - p) ** 2 for y, p in zip(targets, preds))
        ss_tot = sum((y - mean_y) ** 2 for y in targets)
        return 1.0 - (ss_res / ss_tot if ss_tot else 0.0)
