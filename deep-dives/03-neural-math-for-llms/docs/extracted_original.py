"""
LLM ACADEMY — Inside LLMs: Deep Dive 03
Foundational Neural Mathematics for LLM Tensor Transformations
"""
import torch
import torch.nn as nn

def run_neural_math_suite():
    # 1. Embedding lookup
    vocab_size = 5
    embed_dim = 4
    embedding_layer = nn.Embedding(vocab_size, embed_dim)
    input_ids = torch.tensor([[1, 3, 2]])  # Shape: [Batch=1, Seq=3]
    embedded = embedding_layer(input_ids)  # Shape: [1, 3, 4]
    assert embedded.shape == (1, 3, 4)

    # 2. Linear projection worked example
    x = torch.tensor([[2.0, 1.0]])  # Shape: [1, 2]
    W = torch.tensor([[1.0, 0.0, 2.0],
                      [0.0, 3.0, 1.0]])  # Shape: [2, 3]
    y_linear = torch.matmul(x, W)
    expected_linear = torch.tensor([[2.0, 3.0, 5.0]])
    assert torch.allclose(y_linear, expected_linear)

    # 3. Nonlinear expressivity (ReLU)
    relu = nn.ReLU()
    x_test = torch.tensor([-2.0, 0.0, 1.5])
    activated = 3.0 * relu(2.0 * x_test)
    expected_relu = torch.tensor([0.0, 0.0, 9.0])
    assert torch.allclose(activated, expected_relu)

    # 4. Scalar Autograd & Gradient Descent check
    w = torch.tensor(1.0, requires_grad=True, dtype=torch.float64)
    y = 2.0 * w
    loss = (y - 4.0) ** 2
    loss.backward()

    analytic_grad = -8.0
    assert abs(w.grad.item() - analytic_grad) < 1e-6

    # Finite difference check: (f(w + eps) - f(w - eps)) / (2 * eps)
    eps = 1e-6
    loss_plus = (2.0 * (1.0 + eps) - 4.0) ** 2
    loss_minus = (2.0 * (1.0 - eps) - 4.0) ** 2
    num_grad = (loss_plus - loss_minus) / (2.0 * eps)
    assert abs(w.grad.item() - num_grad) < 1e-5

    # Optimizer step
    lr = 0.1
    w_updated = w.item() - lr * w.grad.item()
    loss_updated = (2.0 * w_updated - 4.0) ** 2
    assert abs(w_updated - 1.8) < 1e-6
    assert abs(loss_updated - 0.16) < 1e-6

    print("All mathematical invariants and PyTorch tensor checks passed successfully.")

if __name__ == "__main__":
    run_neural_math_suite()
