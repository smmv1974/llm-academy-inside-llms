"""
LLM ACADEMY — Inside LLMs: Deep Dive 13
Sparse Mixture of Experts (MoE) Layer & Load Tracking in PyTorch
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class ExpertMLP(nn.Module):
    """Individual Expert Feedforward Network."""
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))

class SparseMoELayer(nn.Module):
    """Sparse Top-k Mixture of Experts Layer."""
    def __init__(self, d_model: int, d_ff: int, num_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([ExpertMLP(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x shape: [batch_size * seq_len, d_model]
        batch_seq, d_model = x.shape

        # 1. Router logits & Top-k gating
        router_logits = self.router(x)  # [batch_seq, num_experts]
        topk_logits, topk_indices = torch.topk(router_logits, self.top_k, dim=-1)
        topk_weights = F.softmax(topk_logits, dim=-1)  # Normalized over selected top-k

        # 2. Output aggregation & load histogram
        final_output = torch.zeros_like(x)
        expert_counts = torch.zeros(self.num_experts, dtype=torch.long, device=x.device)

        # Dispatch tokens to assigned experts
        for k_idx in range(self.top_k):
            for exp_id in range(self.num_experts):
                # Find tokens assigned to this expert at rank k_idx
                token_mask = (topk_indices[:, k_idx] == exp_id)
                num_tokens = token_mask.sum().item()
                expert_counts[exp_id] += num_tokens

                if num_tokens > 0:
                    selected_tokens = x[token_mask]
                    expert_out = self.experts[exp_id](selected_tokens)
                    weights = topk_weights[token_mask, k_idx].unsqueeze(-1)
                    final_output[token_mask] += weights * expert_out

        return final_output, expert_counts

# Verification Suite
if __name__ == '__main__':
    torch.manual_seed(42)

    # 1. Canonical Worked Example Verification
    # Expert 1 output: [2.0, 0.0], Expert 2 output: [0.0, 4.0]
    # Normalized weights: 0.70, 0.30 -> Expected Output: [1.40, 1.20]
    out_1 = torch.tensor([2.0, 0.0])
    out_2 = torch.tensor([0.0, 4.0])
    w_1 = 0.70
    w_2 = 0.30

    combined_output = (w_1 * out_1) + (w_2 * out_2)
    print("Combined Output:", combined_output.tolist())
    assert torch.allclose(combined_output, torch.tensor([1.40, 1.20]), atol=1e-3)
    print("Canonical Source Math Verified: [1.40, 1.20]")

    # 2. Parameter Accounting Verification
    E, P, k = 4, 1000, 2
    stored_params = E * P
    active_params = k * P
    print(f"Stored Expert Params: {stored_params}, Active Expert Params: {active_params}")
    assert stored_params == 4000 and active_params == 2000
    print("Parameter Accounting Verified: 4P Stored vs 2P Active")

    # 3. Load Imbalance Verification (top-1 illustration only)
    # 8 tokens routed with distribution [6, 2, 0, 0]
    assignment_counts = torch.tensor([6, 2, 0, 0])
    total_assigned = assignment_counts.sum().item()
    print("Assignment Histogram:", assignment_counts.tolist())
    assert total_assigned == 8
    print("Load Imbalance Scenario [6, 2, 0, 0] Verified Successfully.")


    # 4. Execute the actual MoE layer with controlled router logits.
    x = torch.eye(8)
    moe = SparseMoELayer(d_model=8, d_ff=16, num_experts=4, top_k=2)
    balanced = torch.tensor([[3., 2., 0., -1.]] * 4 + [[0., -1., 3., 2.]] * 4)
    skewed = torch.tensor([[3., 2., 0., -1.]] * 8)

    for name, logits in [("Balanced", balanced), ("Skewed", skewed)]:
        with torch.no_grad():
            moe.router.weight.copy_(logits.T)
            scores = moe.router(x)
            selected, indices = scores.topk(moe.top_k, dim=-1)
            weights = F.softmax(selected, dim=-1)
            output, counts = moe(x)
            # Dense reference: evaluates every expert for every token.
            gates = torch.zeros_like(scores).scatter(1, indices, weights)
            all_outputs = torch.stack([expert(x) for expert in moe.experts], dim=1)
            reference = (gates.unsqueeze(-1) * all_outputs).sum(dim=1)
            assert torch.allclose(output, reference, atol=1e-6)
            assert counts.sum().item() == 16
            assert torch.allclose(weights.sum(dim=-1), torch.ones(8))
            print(f"\n{name} routing:")
            print("First token logits:", scores[0].tolist())
            print("First token expert IDs:", indices[0].tolist())
            print("First token weights:", [round(v, 4) for v in weights[0].tolist()])
            print("Input / logits / output shapes:", tuple(x.shape), tuple(scores.shape), tuple(output.shape))
            print("Expert counts:", counts.tolist())
            print("Assignments:", counts.sum().item())
            print("Sparse vs dense reference: PASS")
            # Illustrative auxiliary loss: f is assignment-normalized;
            # p is mean full-router softmax, not selected-only softmax.
            f = counts.float() / counts.sum()
            p = scores.softmax(dim=-1).mean(dim=0)
            aux = moe.num_experts * (f * p).sum()
            print(f"Unscaled auxiliary loss: {aux.item():.4f}")
            expected = [4, 4, 4, 4] if name == "Balanced" else [8, 8, 0, 0]
            assert counts.tolist() == expected

    # 5. Capacity audit: diagnostic only; no assignments are dropped.
    import math
    capacity = math.ceil(1.0 * x.shape[0] * moe.top_k / moe.num_experts)
    overflow = (counts - capacity).clamp_min(0)
    print("\nCapacity per expert:", capacity)
    print("Skewed overflow assignments:", overflow.tolist())
    print("Total potential overflow:", overflow.sum().item())
    expert_params = sum(p.numel() for p in moe.experts[0].parameters())
    print("Actual expert params stored / active per token:", expert_params * moe.num_experts, expert_params * moe.top_k)
    print("All checks passed.")
