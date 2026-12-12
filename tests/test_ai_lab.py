"""Automated tests verifying ML, Deep Learning, Attention, and RAG modules."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


linreg_mod = _load_module("linreg_mod", "01_machine_learning/linear_regression_gd.py")
mlp_mod = _load_module("mlp_mod", "02_deep_learning/mlp_backprop.py")
attn_mod = _load_module("attn_mod", "03_generative_ai_llms/scaled_dot_product_attention.py")
rag_mod = _load_module("rag_mod", "03_generative_ai_llms/mini_rag_pipeline.py")


class TestAIMLGenAILab(unittest.TestCase):
    def test_linear_regression_fits_exact_line(self) -> None:
        xs = [[1.0], [2.0], [3.0], [4.0], [5.0]]
        ys = [5.0, 8.0, 11.0, 14.0, 17.0]  # y = 3x + 2
        model = linreg_mod.LinearRegressionGD(learning_rate=0.05, epochs=1200)
        history = model.fit(xs, ys)
        self.assertLess(history[-1], 1e-4)
        self.assertGreater(model.r2_score(xs, ys), 0.999)

    def test_mlp_learns_xor_gate(self) -> None:
        xs = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
        ys = [0.0, 1.0, 1.0, 0.0]
        mlp = mlp_mod.TwoLayerMLP(input_dim=2, hidden_dim=4, lr=0.9, seed=7)
        loss = mlp.train(xs, ys, epochs=3500)
        self.assertLess(loss, 0.02)
        preds = [1 if mlp.forward(x)[1] >= 0.5 else 0 for x in xs]
        self.assertEqual(preds, [0, 1, 1, 0])

    def test_scaled_dot_product_attention_weights_sum_to_one(self) -> None:
        q = [[1.0, 0.0], [0.0, 1.0]]
        k = [[1.0, 0.0], [0.5, 0.5]]
        v = [[10.0, 0.0], [0.0, 10.0]]
        outputs, weights = attn_mod.scaled_dot_product_attention(q, k, v)
        self.assertEqual(len(outputs), 2)
        for row in weights:
            self.assertAlmostEqual(sum(row), 1.0, places=6)

    def test_mini_rag_retrieves_relevant_chunk(self) -> None:
        docs = [
            "Retrieval Augmented Generation combines vector search with large language models.",
            "Operating systems manage CPU scheduling, virtual memory, and process synchronization.",
            "Relational DBMS engines use B-Tree indexes and ACID transactions in SQL.",
        ]
        rag = rag_mod.MiniRAGRetriever(docs)
        hits = rag.retrieve("How does RAG work with language models?", top_k=1)
        self.assertIn("Retrieval Augmented Generation", hits[0][0])
        prompt = rag.build_grounded_prompt("What is RAG?", top_k=1)
        self.assertIn("Question: What is RAG?", prompt)


if __name__ == "__main__":
    unittest.main()
