"""LLM ACADEMY · Deep Dive 03 · Student exercise

Fill in each TODO, then run tests with:
    python -m unittest discover -s tests -v

This file is intentionally incomplete and should FAIL student tests until solved.
Do not open solutions/neural_math_for_llms.py until you have tried the tasks.
"""

import torch
import torch.nn as nn


def embedding_lookup(input_ids: torch.Tensor, vocab_size: int = 5, embed_dim: int = 4) -> torch.Tensor:
    """TODO 1: map token IDs [B,T] to embeddings [B,T,D].

    Use nn.Embedding(vocab_size, embed_dim) and return its output.
    No fixed random seed is needed: tests check dimensions, not vector values.
    """
    # TODO: replace the next line with the embedding lookup.
    raise NotImplementedError("TODO 1: embedding lookup")


def linear_projection(x: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """TODO 2: compute x @ W with torch.matmul.

    x=[[2,1]], W=[[1,0,2],[0,3,1]] -> [[2,3,5]].
    Check x.shape[-1] matches W.shape[0] before multiplying.
    """
    raise NotImplementedError("TODO 2: matrix multiplication")


def nonlinear_transform(x: torch.Tensor) -> torch.Tensor:
    """TODO 3: apply 3*ReLU(2*x).

    Input [-2,0,1.5] should produce [0,0,9].
    """
    raise NotImplementedError("TODO 3: nonlinear activation")


def gradient_step(initial_w: float = 1.0, learning_rate: float = 0.1) -> tuple[float, float, float, float]:
    """TODO 4: one autograd-backed gradient step, returning four floats.

    1. w = torch.tensor(initial_w, dtype=torch.float64, requires_grad=True)
    2. y = 2*w; loss = (y-4)**2
    3. loss.backward(); grad = w.grad.item()
    4. w_new = w.item() - learning_rate*grad
    5. new_loss = (2*w_new-4)**2
    Return (loss.item(), grad, w_new, new_loss).
    For initial_w=1 and lr=0.1 -> (4, -8, 1.8, 0.16).
    """
    raise NotImplementedError("TODO 4: gradient and SGD update")


if __name__ == "__main__":
    # The exercise intentionally raises NotImplementedError before completion.
    print("Complete the TODO functions, then run the tests.")
