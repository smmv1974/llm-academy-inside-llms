"""STUDENT EXERCISE — Deep Dive 04: scaled dot-product attention.

Complete the TODOs in the functions below. Refer to docs/lesson_notes.md.
Run tests/student_checks.py to verify your answers.
"""
import numpy as np


def stable_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """TODO 1: Return numerically stable probabilities along ``axis``.

    1. Subtract the maximum along ``axis`` with keepdims=True.
    2. Exponentiate the shifted array.
    3. Divide by the exponentials' sum along the same axis.
    """
    raise NotImplementedError("TODO 1: implement stable_softmax")


def scaled_dot_product_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """TODO 2–5: Implement attention with Q/K/V shapes [B,T,D].

    TODO 2: Calculate d_k and scores = (Q @ K.transpose(-1,-2))/sqrt(d_k).
    TODO 3: If mask is given, block zero-valued positions before softmax.
    TODO 4: Apply stable_softmax over the *last* (key-position) axis.
    TODO 5: Compute output = attention_weights @ V; return both.

    Stretch: explicitly reject query rows where all keys are masked out.
    """
    raise NotImplementedError("TODO 2–5: implement scaled_dot_product_attention")


if __name__ == "__main__":
    q = np.array([[[1., 0.]]])
    k = np.array([[[1., 0.], [0., 1.]]])
    v = np.array([[[2., 0.], [0., 4.]]])
    output, weights = scaled_dot_product_attention(q, k, v)
    print("Weights:", weights)
    print("Output:", output)
