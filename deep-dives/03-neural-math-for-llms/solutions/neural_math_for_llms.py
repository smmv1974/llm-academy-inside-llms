"""LLM ACADEMY · Inside the Code · Deep Dive 03

Neural mathematics for LLMs: embeddings, matrix projections, ReLU and autograd.

This is the executable Python example extracted from the course's Deep Dive 03
source, with explanatory comments and visible intermediate results. It is a
teaching exercise, NOT an implementation of a complete transformer or LLM.

Run from the lesson directory:
    python solutions/neural_math_for_llms.py
"""

import torch
import torch.nn as nn


def run_neural_math_suite():
    """Run four small mathematical demonstrations with correctness assertions."""
    # 1. EMBEDDING LOOKUP ---------------------------------------------------
    # A token ID is an integer index into a learnable table of shape
    # [vocabulary_size, embedding_dimension]. Here each token gets 4 features.
    # Random initialization is used ONLY to illustrate tensor shape; the
    # numerical embedding values do not represent learned language meaning.
    vocab_size = 5
    embed_dim = 4
    embedding_layer = nn.Embedding(vocab_size, embed_dim)

    # Shape contracts: input_ids [B=1, T=3] -> embedded [B=1, T=3, D=4].
    input_ids = torch.tensor([[1, 3, 2]], dtype=torch.long)
    embedded = embedding_layer(input_ids)
    assert embedded.shape == (1, 3, 4)
    print(f"1. Embedding: input {tuple(input_ids.shape)} -> {tuple(embedded.shape)}")

    # 2. LINEAR PROJECTION --------------------------------------------------
    # Row-vector convention: [1, 2] @ [2, 3] -> [1, 3].
    # The first output feature is 2*1 + 1*0 = 2, the second is 3, third is 5.
    x = torch.tensor([[2.0, 1.0]])
    W = torch.tensor([[1.0, 0.0, 2.0],
                      [0.0, 3.0, 1.0]])
    y_linear = torch.matmul(x, W)
    expected_linear = torch.tensor([[2.0, 3.0, 5.0]])
    assert torch.allclose(y_linear, expected_linear)
    print(f"2. Linear projection: {y_linear.tolist()} (shape {tuple(y_linear.shape)})")

    # IMPORTANT: nn.Linear(2, 3) stores its weight with shape [3, 2], because
    # PyTorch calculates input @ weight.T + bias. W above is [2, 3].

    # 3. NONLINEAR ACTIVATION ----------------------------------------------
    # ReLU(z) = max(0, z). On negative inputs it clamps the intermediate
    # activation to zero; this behavior cannot be obtained by linear scaling.
    relu = nn.ReLU()
    x_test = torch.tensor([-2.0, 0.0, 1.5])
    activated = 3.0 * relu(2.0 * x_test)
    expected_relu = torch.tensor([0.0, 0.0, 9.0])
    assert torch.allclose(activated, expected_relu)
    print(f"3. ReLU composition: {activated.tolist()}")

    # 4. AUTOGRAD + ONE GRADIENT-DESCENT STEP ------------------------------
    # We want prediction y = 2*w to match target 4.
    # At w=1: y=2 and loss L=(y-4)^2=4.
    w = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    y = 2.0 * w
    loss = (y - 4.0) ** 2

    # Backpropagation computes dL/dw via the chain rule, not the update itself.
    loss.backward()
    assert w.grad is not None
    analytic_grad = -8.0  # d/dw[(2w-4)^2] = 4(2w-4); at w=1 -> -8
    assert abs(w.grad.item() - analytic_grad) < 1e-6

    # Finite-difference gradient: symmetric numerical approximation.
    # Float64 avoids excessive rounding error for a tiny epsilon.
    eps = 1e-6
    loss_plus = (2.0 * (1.0 + eps) - 4.0) ** 2
    loss_minus = (2.0 * (1.0 - eps) - 4.0) ** 2
    num_grad = (loss_plus - loss_minus) / (2.0 * eps)
    assert abs(w.grad.item() - num_grad) < 1e-5

    # SGD update: w <- w - learning_rate * gradient.
    lr = 0.1
    w_updated = w.item() - lr * w.grad.item()
    loss_updated = (2.0 * w_updated - 4.0) ** 2
    assert abs(w_updated - 1.8) < 1e-6
    assert abs(loss_updated - 0.16) < 1e-6
    print(f"4. Autograd: loss={loss.item():.2f}, gradient={w.grad.item():.2f}")
    print(f"   Finite difference gradient={num_grad:.6f}")
    print(f"   SGD step: w={w_updated:.1f}, new loss={loss_updated:.2f}")
    print("All mathematical invariants and PyTorch tensor checks passed successfully.")


if __name__ == "__main__":
    run_neural_math_suite()
