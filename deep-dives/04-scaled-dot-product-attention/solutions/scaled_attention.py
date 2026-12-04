"""LLM Academy — Inside the Code 04: scaled dot-product attention.

Teaching implementation of A = softmax(Q K^T / sqrt(d_k)) and Y = A V.
Uses NumPy only; does not train a model or implement multi-head attention.
"""
from __future__ import annotations

import numpy as np


def stable_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Convert scores to probabilities along ``axis`` without overflow.

    Subtracting the maximum doesn't change softmax probabilities and makes
    exponentiation numerically stable for large positive scores.
    All values in each normalized row must be finite.
    """
    logits = np.asarray(logits)
    if not np.isfinite(logits).all():
        raise ValueError("Softmax expects finite, unmasked scores")
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=axis, keepdims=True)


def scaled_dot_product_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return context vectors and attention weights.

    Shape contract: Q=[B,T_q,D_k], K=[B,T_k,D_k], V=[B,T_k,D_v].
    If specified, ``mask`` contains 1/True for *allowed* Q-to-K pairs
    and 0/False for *blocked* pairs, broadcastable to [B,T_q,T_k].
    Unlike the source's -1e9 approximation, a completely blocked row is
    explicitly rejected because it has no meaningful attention distribution.
    """
    q, k, v = (np.asarray(x, dtype=np.float64) for x in (q, k, v))
    if any(x.ndim != 3 for x in (q, k, v)):
        raise ValueError("Q, K and V must all have three dimensions")
    if q.shape[0] != k.shape[0] or k.shape[0] != v.shape[0]:
        raise ValueError("Batch dimensions must match")
    if q.shape[-1] != k.shape[-1] or q.shape[-1] == 0:
        raise ValueError("Query/key feature dimensions must match and be nonzero")
    if k.shape[1] != v.shape[1]:
        raise ValueError("Key and value sequence lengths must match")
    if not (np.isfinite(q).all() and np.isfinite(k).all() and np.isfinite(v).all()):
        raise ValueError("Inputs must contain finite numbers")

    # [B,T_q,D_k] @ [B,D_k,T_k] -> [B,T_q,T_k].
    d_k = q.shape[-1]
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) / np.sqrt(d_k)

    if mask is None:
        weights = stable_softmax(scores, axis=-1)
    else:
        allowed = np.asarray(mask).astype(bool)
        try:
            allowed = np.broadcast_to(allowed, scores.shape)
        except ValueError as exc:
            raise ValueError("Mask cannot broadcast to attention score shape") from exc
        if not np.all(np.any(allowed, axis=-1)):
            raise ValueError("Every query must have at least one allowed key")
        # Set blocked positions to -inf and exclude them from the row maximum.
        masked_scores = np.where(allowed, scores, -np.inf)
        row_max = np.max(masked_scores, axis=-1, keepdims=True)
        exp_scores = np.where(allowed, np.exp(masked_scores - row_max), 0.0)
        weights = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)

    # [B,T_q,T_k] @ [B,T_k,D_v] -> [B,T_q,D_v].
    output = np.matmul(weights, v)
    return output, weights


def main() -> None:
    """Reproduce the numerical example supplied in Lesson 04."""
    q = np.array([[[1.0, 0.0]]])
    k = np.array([[[1.0, 0.0], [0.0, 1.0]]])
    v = np.array([[[2.0, 0.0], [0.0, 4.0]]])
    output, weights = scaled_dot_product_attention(q, k, v)
    print("Attention Weights:", weights[0, 0])
    print("Contextual Output:", output[0, 0])
    assert np.allclose(weights[0, 0], [0.6698, 0.3302], atol=1e-3)
    assert np.allclose(output[0, 0], [1.3396, 1.3208], atol=1e-3)
    print("Deep Dive 04 mathematical invariants verified successfully.")


if __name__ == "__main__":
    main()
