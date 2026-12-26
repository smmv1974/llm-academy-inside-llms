# LLM ACADEMY — Inside the Code: CW-11
## Alignment and Adaptation — Implementing SFT and DPO in PyTorch

This standalone companion is adapted from Topic 11, sections 10, 11 and 13. It is an execution lab, not an end-to-end trainer. The original DPO function and two verification tests are retained, missing Tuple import fixed, unused nn import removed, and the specified margin sweep and response-only log-probability experiment implemented. Tested with PyTorch 2.10.0 CPU.

## Canonical executable Python
```python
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

```

## Actual terminal output
```text
Calculated DPO Loss: 0.3133
DPO Mathematical Invariant Verified Successfully.
Gradient on chosen parameter: -0.1888 (Correctly pushes chosen likelihood up)
Margin   Loss     Gradient
-2.0     1.3133   -0.3655
+0.0     0.6931   -0.2500
+2.0     0.3133   -0.1345
Response tokens: 2
Sequence log-probability: -2.7726
Response-only SFT loss: 1.3863
```

## Teaching notes
- SFT uses demonstrations; this lab computes a response-token mean negative log-likelihood. Prompt tokens remain context, even when their prediction losses are masked.
- DPO uses four sequence log-probabilities per pair, comparing policy chosen-minus-rejected against reference chosen-minus-rejected. Reference scores should be computed without gradients in a full implementation. This toy function assumes fixed reference inputs.
- Loss = -log sigmoid(beta * delta), gradient with respect to delta = -beta * sigmoid(-beta * delta). At delta=2 and beta=.5, loss=.3132617. Test 2 uses delta=1, not 2.
- Test 1 uses synthetic numerical fixtures, not jointly normalized probabilities for two realistic distinct responses. Diagnostic rewards are detached; the loss is not detached.
- The helper shifts targets by one position, gathers log-softmax values, masks non-response targets and returns the masked values and shifted mask. Uniform four-token vocabulary means each target log-probability is -ln(4). Two response tokens sum to -2 ln(4); the token mean NLL is ln(4). No padding is present.
- The helper is demonstrated independently; the DPO tests use supplied scalar log-probabilities. A real trainer would compute policy and frozen reference sequence scores from model forwards, handle padding and use an optimizer.
- The margin sweep is not a model training curve. No behavioral evaluation was performed. Suggested held-out rubric: instruction following, factual accuracy, safety and conciseness. Label noise, verbosity bias and possible downstream regressions remain relevant. DPO avoids an explicit reward model and PPO loop in its standard formulation, but resource savings vary.

## Run locally
Install PyTorch in your Python environment, then run `python alignment_dpo.py`. No downloads, GPU, model weights or dataset required after PyTorch is installed.
