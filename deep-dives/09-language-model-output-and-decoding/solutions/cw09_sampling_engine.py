# Code walkthrough: Sampling Engine: Temperature, Top-k, Top-p and Constraints
# Source: user-provided original cw09_sampling_engine(1).py
# This is the reference implementation used in the video.
# Read the original program in docs/extracted_original.py for comparison.

"""
LLM ACADEMY — Inside LLMs: Deep Dive 09
Complete Autoregressive Sampling Engine with Top-k, Top-p, and Constraints
"""
import torch
import torch.nn.functional as F
from typing import Optional, List, Tuple

def sample_next_token(
    logits: torch.Tensor,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    repetition_penalty: float = 1.0,
    generated_tokens: Optional[List[int]] = None,
    allowed_mask: Optional[torch.Tensor] = None,
    generator: Optional[torch.Generator] = None
) -> Tuple[int, torch.Tensor]:
    """
    Filters and samples the next token ID from raw vocabulary logits.
    """
    scores = logits.clone()

    # 1. Repetition penalty
    if repetition_penalty != 1.0 and generated_tokens:
        for token_id in set(generated_tokens):
            if scores[token_id] > 0:
                scores[token_id] /= repetition_penalty
            else:
                scores[token_id] *= repetition_penalty

    # 2. Grammar / Schema Masking (Constrained Decoding)
    if allowed_mask is not None:
        scores[~allowed_mask] = -float('inf')

    # 3. Greedy Branch (Temperature = 0)
    if temperature == 0.0:
        next_token = torch.argmax(scores).item()
        probs = torch.zeros_like(scores)
        probs[next_token] = 1.0
        return next_token, probs

    # 4. Temperature Scaling & Stable Softmax
    scores = scores / temperature
    scores = scores - torch.max(scores)  # Shift for stability
    probs = F.softmax(scores, dim=-1)

    # 5. Top-k Filtering
    if top_k > 0:
        top_k = min(top_k, probs.size(-1))
        indices_to_remove = probs < torch.topk(probs, top_k)[0][..., -1, None]
        probs[indices_to_remove] = 0.0
        probs = probs / probs.sum(dim=-1, keepdim=True)

    # 6. Top-p (Nucleus) Filtering
    if top_p < 1.0:
        sorted_probs, sorted_indices = torch.sort(probs, descending=True)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)
        sorted_indices_to_remove = cumulative_probs > top_p
        # Shift to retain the first token exceeding top_p
        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
        sorted_indices_to_remove[..., 0] = 0
        indices_to_remove = sorted_indices[sorted_indices_to_remove]
        probs[indices_to_remove] = 0.0
        probs = probs / probs.sum(dim=-1, keepdim=True)

    # 7. Seeded Multinomial Sampling
    next_token = torch.multinomial(probs, num_samples=1, generator=generator).item()
    return next_token, probs

# Verification Suite
if __name__ == "__main__":
    # Test 1: Temperature Scaling Verification
    z = torch.tensor([2.0, 1.0, 0.0])
    _, p_t1 = sample_next_token(z, temperature=1.0)
    assert torch.allclose(p_t1, torch.tensor([0.6652, 0.2447, 0.0900]), atol=1e-3)

    _, p_t05 = sample_next_token(z, temperature=0.5)
    assert torch.allclose(p_t05, torch.tensor([0.8668, 0.1173, 0.0159]), atol=1e-3)

    # Test 2: Top-k Truncation Verification
    test_probs = torch.tensor([0.50, 0.30, 0.15, 0.05])
    # Reverse logits to match test_probs under softmax
    mock_logits = torch.log(test_probs)
    _, p_top2 = sample_next_token(mock_logits, temperature=1.0, top_k=2)
    assert torch.allclose(p_top2, torch.tensor([0.6250, 0.3750, 0.0, 0.0]), atol=1e-3)

    print("All Deep Dive 09 sampling engine invariants verified successfully.")
