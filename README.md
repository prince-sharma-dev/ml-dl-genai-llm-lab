# ML, Deep Learning & Generative AI / LLM Lab

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![Machine Learning](https://img.shields.io/badge/Machine%20Learning-Algorithms-F59E0B?style=for-the-badge)
![Deep Learning](https://img.shields.io/badge/Deep%20Learning-Neural%20Nets-EC4899?style=for-the-badge)
![GenAI & LLMs](https://img.shields.io/badge/GenAI%20%26%20LLMs-Attention%20%2B%20RAG-8B5CF6?style=for-the-badge)

Hands-on, zero-dependency reference implementations covering core **Machine Learning**, **Deep Learning**, **Generative AI**, and **Large Language Model (LLM)** building blocks from first principles—designed for clarity, mathematical transparency, and unit-tested verification.

---

## Lab Modules

| Track | Module | Concepts Covered |
| :--- | :--- | :--- |
| **01 · Machine Learning** | [`01_machine_learning/linear_regression_gd.py`](./01_machine_learning/linear_regression_gd.py) | Batch Gradient Descent, MSE loss, $R^2$ evaluation |
| **02 · Deep Learning** | [`02_deep_learning/mlp_backprop.py`](./02_deep_learning/mlp_backprop.py) | 2-layer MLP, Sigmoid activation, Backpropagation (XOR solver) |
| **03 · Generative AI & LLMs** | [`03_generative_ai_llms/scaled_dot_product_attention.py`](./03_generative_ai_llms/scaled_dot_product_attention.py) | Transformer $Q, K, V$ Scaled Dot-Product Self-Attention & Softmax |
| **03 · Generative AI & LLMs** | [`03_generative_ai_llms/mini_rag_pipeline.py`](./03_generative_ai_llms/mini_rag_pipeline.py) | Document chunking, TF-IDF cosine retrieval & grounded LLM prompt assembly |

---

## Run All Lab Verification Tests

```bash
py -m unittest discover -s tests -v
```
