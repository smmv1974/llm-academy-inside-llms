"""
LLM ACADEMY — Inside LLMs: Deep Dive 04
Scaled Dot-Product Attention Engine with Stable Softmax and Masking
"""
import numpy as np

def stable_softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    """Numerically stable softmax subtracting row-wise maximum."""
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=axis, keepdims=True)

def scaled_dot_product_attention(
    q: np.ndarray,
    k: np.ndarray,
    v: np.ndarray,
    mask: np.ndarray = None
) -> tuple[np.ndarray, np.ndarray]:
    """
    Computes A = softmax(QK^T / sqrt(d_k) + M) and Y = AV.
    q: [Batch, Q_seq, d_k]
    k: [Batch, K_seq, d_k]
    v: [Batch, K_seq, d_v]
    """
    d_k = q.shape[-1]
    scores = np.matmul(q, np.swapaxes(k, -1, -2)) / np.sqrt(d_k)
    
    if mask is not None:
        scores = np.where(mask == 0, -1e9, scores)
        
    weights = stable_softmax(scores, axis=-1)
    output = np.matmul(weights, v)
    return output, weights

# Verification of Canonical Deep Dive 04 Worked Example
if __name__ == "__main__":
    q = np.array([[[1.0, 0.0]]])        # [1, 1, 2]
    k = np.array([[[1.0, 0.0],          # [1, 2, 2]
                   [0.0, 1.0]]])
    v = np.array([[[2.0, 0.0],          # [1, 2, 2]
                   [0.0, 4.0]]])
    
    out, attn_weights = scaled_dot_product_attention(q, k, v)
    
    print("Attention Weights:", attn_weights[0, 0])
    print("Contextual Output:", out[0, 0])
    
    assert np.allclose(attn_weights[0, 0], [0.6698, 0.3302], atol=1e-3)
    assert np.allclose(out[0, 0], [1.3396, 1.3208], atol=1e-3)
    print("Deep Dive 04 mathematical invariants verified successfully.")
