"""
LLM ACADEMY — Inside LLMs: Deep Dive 11
Direct Preference Optimization (DPO) Loss & Log-Odds Margin Verification
"""
from typing import Tuple
import torch
import torch.nn.functional as F

def compute_dpo_loss(
    policy_chosen_logps: torch.Tensor,
    policy_rejected_logps: torch.Tensor,
    ref_chosen_logps: torch.Tensor,
    ref_rejected_logps: torch.Tensor,
    beta: float = 0.5
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Computes pairwise DPO loss using numerically stable logsigmoid.
    L_DPO = -E[log sigma(beta * ((log pi(y_w|x) - log pi(y_l|x)) - (log ref(y_w|x) - log ref(y_l|x))))]
    """
    policy_log_ratios = policy_chosen_logps - policy_rejected_logps
    ref_log_ratios = ref_chosen_logps - ref_rejected_logps
    
    # Margin bracket: Delta_policy - Delta_ref
    logits = policy_log_ratios - ref_log_ratios
    scaled_logits = beta * logits
    
    # Negative log-sigmoid loss
    loss = -F.logsigmoid(scaled_logits)
    
    # Implicit reward margins for tracking
    chosen_rewards = beta * (policy_chosen_logps - ref_chosen_logps).detach()
    rejected_rewards = beta * (policy_rejected_logps - ref_rejected_logps).detach()
    
    return loss.mean(), chosen_rewards, rejected_rewards

def response_logps(logits, input_ids, response_mask):
    # Position t predicts token t+1; mask identifies target response tokens.
    token_logps = F.log_softmax(logits[:, :-1], dim=-1).gather(
        -1, input_ids[:, 1:].unsqueeze(-1)
    ).squeeze(-1)
    mask = response_mask[:, 1:].bool()
    return token_logps.masked_fill(~mask, 0.0), mask

# Verification Suite
if __name__ == "__main__":
    # Test 1: Canonical Source Numerical Worked Example
    # Bracket = 2.0, beta = 0.5 -> loss ≈ 0.313
    beta = 0.5
    policy_chosen = torch.tensor([0.0])
    policy_rejected = torch.tensor([-2.0])  # Policy diff = +2.0
    ref_chosen = torch.tensor([0.0])
    ref_rejected = torch.tensor([0.0])     # Ref diff = 0.0 -> Bracket = 2.0 - 0.0 = 2.0
    
    loss, chosen_r, rejected_r = compute_dpo_loss(
        policy_chosen, policy_rejected, ref_chosen, ref_rejected, beta=beta
    )
    
    print(f"Calculated DPO Loss: {loss.item():.4f}")
    assert abs(loss.item() - 0.3133) < 1e-3, f"Expected 0.3133, got {loss.item()}"
    print("DPO Mathematical Invariant Verified Successfully.")
    
    # Test 2: Gradient Direction Audit
    # Parameterized scalar margin: verify that minimizing loss increases policy_chosen
    theta = torch.tensor([0.0], requires_grad=True)
    scalar_loss, _, _ = compute_dpo_loss(
        theta, torch.tensor([-1.0]), ref_chosen, ref_rejected, beta=beta
    )
    scalar_loss.backward()
    assert theta.grad.item() < 0, "Gradient must be negative to push theta higher"
    print(f"Gradient on chosen parameter: {theta.grad.item():.4f} (Correctly pushes chosen likelihood up)")

    # Test 3: Sweep scalar margins relative to a zero reference margin.
    print("Margin   Loss     Gradient")
    for delta in [-2.0, 0.0, 2.0]:
        margin = torch.tensor([delta], requires_grad=True)
        value = -F.logsigmoid(beta * margin).mean()
        value.backward()
        print(f"{delta:+.1f}     {value.item():.4f}   {margin.grad.item():+.4f}")

    # Test 4: Toy response-only SFT and sequence log-probability.
    # Four tokens: two prompt tokens, two response tokens; uniform vocabulary.
    ids = torch.tensor([[0, 1, 2, 3]])
    mask = torch.tensor([[False, False, True, True]])
    logits = torch.zeros(1, 4, 4)
    token_logps, shifted_mask = response_logps(logits, ids, mask)
    sequence_logps = token_logps.sum(dim=-1)
    sft_loss = -token_logps.sum() / shifted_mask.sum()
    print(f"Response tokens: {shifted_mask.sum().item()}")
    print(f"Sequence log-probability: {sequence_logps.item():.4f}")
    print(f"Response-only SFT loss: {sft_loss.item():.4f}")

