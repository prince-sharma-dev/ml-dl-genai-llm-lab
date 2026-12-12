"""Scaled Dot-Product Self-Attention (core Transformer & LLM mechanism)."""

from __future__ import annotations

import math


def softmax(scores: list[float]) -> list[float]:
    """Numerically stable softmax over a 1D score vector."""
    max_score = max(scores)
    exps = [math.exp(s - max_score) for s in scores]
    total = sum(exps)
    return [val / total for val in exps]


def scaled_dot_product_attention(
    queries: list[list[float]],
    keys: list[list[float]],
    values: list[list[float]],
) -> tuple[list[list[float]], list[list[float]]]:
    """Compute Attention(Q, K, V) = softmax((Q @ K^T) / sqrt(d_k)) @ V.

    Returns (context_vectors, attention_weights).
    """
    d_k = len(queries[0])
    scale = math.sqrt(d_k)
    attention_weights: list[list[float]] = []
    outputs: list[list[float]] = []

    for q in queries:
        raw_scores = [sum(q_i * k_i for q_i, k_i in zip(q, k)) / scale for k in keys]
        weights = softmax(raw_scores)
        attention_weights.append(weights)

        d_v = len(values[0])
        context = [
            sum(weights[t] * values[t][dim] for t in range(len(values)))
            for dim in range(d_v)
        ]
        outputs.append(context)

    return outputs, attention_weights
