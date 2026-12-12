"""Two-layer Multi-Layer Perceptron (MLP) with backpropagation from scratch."""

from __future__ import annotations

import math
import random


def _sigmoid(z: float) -> float:
    return 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z))))


def _sigmoid_deriv_from_output(sig_out: float) -> float:
    return sig_out * (1.0 - sig_out)


class TwoLayerMLP:
    """2-input -> hidden -> 1-output neural network trained via backpropagation."""

    def __init__(self, input_dim: int, hidden_dim: int, lr: float = 0.8, seed: int = 42) -> None:
        rng = random.Random(seed)
        self.lr = lr
        self.w1 = [[rng.uniform(-1.0, 1.0) for _ in range(hidden_dim)] for _ in range(input_dim)]
        self.b1 = [0.0] * hidden_dim
        self.w2 = [rng.uniform(-1.0, 1.0) for _ in range(hidden_dim)]
        self.b2 = 0.0

    def forward(self, x: list[float]) -> tuple[list[float], float]:
        """Run forward pass and return (hidden_activations, output_probability)."""
        hidden = [
            _sigmoid(sum(x[i] * self.w1[i][h] for i in range(len(x))) + self.b1[h])
            for h in range(len(self.b1))
        ]
        out = _sigmoid(sum(hidden[h] * self.w2[h] for h in range(len(hidden))) + self.b2)
        return hidden, out

    def train(self, dataset_x: list[list[float]], dataset_y: list[float], epochs: int = 3000) -> float:
        """Train network using binary-target MSE gradient updates and return final loss."""
        final_loss = 0.0
        for _ in range(epochs):
            loss_sum = 0.0
            for x, target in zip(dataset_x, dataset_y):
                hidden, out = self.forward(x)
                error = target - out
                loss_sum += error * error

                d_out = error * _sigmoid_deriv_from_output(out)
                d_hidden = [
                    d_out * self.w2[h] * _sigmoid_deriv_from_output(hidden[h])
                    for h in range(len(hidden))
                ]

                for h in range(len(hidden)):
                    self.w2[h] += self.lr * d_out * hidden[h]
                self.b2 += self.lr * d_out

                for i in range(len(x)):
                    for h in range(len(hidden)):
                        self.w1[i][h] += self.lr * d_hidden[h] * x[i]
                for h in range(len(hidden)):
                    self.b1[h] += self.lr * d_hidden[h]

            final_loss = loss_sum / len(dataset_x)
        return final_loss
