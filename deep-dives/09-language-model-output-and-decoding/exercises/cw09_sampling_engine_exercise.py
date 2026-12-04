# STUDENT EXERCISE — Sampling Engine: Temperature, Top-k, Top-p and Constraints
# Fill in the TODOs, then run tests/student_checks.py.
# Some demonstrations will fail until the required functions are complete.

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
    # TODO: Implement sample_next_token. Follow the requirements in ../docs/lesson_notes.md
    raise NotImplementedError("Implement sample_next_token")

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
