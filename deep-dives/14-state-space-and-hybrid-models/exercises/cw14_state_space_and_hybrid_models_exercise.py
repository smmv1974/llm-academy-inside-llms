"""
LLM ACADEMY — INSIDE THE CODE | CW-14
State-space recurrence, influence decay and hybrid memory accounting.
Educational toy LTI recurrence, not a production Mamba implementation.
"""
import torch
import torch.nn as nn
from typing import List, Tuple


def run_scalar_recurrence(x_seq: List[float], a: float = 0.5,
                          b: float = 1.0, h0: float = 0.0) -> List[float]:
    """Computes h_t = a * h_{t-1} + b * x_t."""
    # TODO: Start with h0, iterate over x_seq and append a*h_previous + b*x to the states list.
    raise NotImplementedError("Implement run_scalar_recurrence")


class ToyVectorSSM(nn.Module):
    """Modular vector state-space recurrence layer with fixed parameters."""
    def __init__(self, d_in: int, d_state: int):
        super().__init__()
        self.d_state = d_state
        self.A_diag = nn.Parameter(torch.ones(d_state) * 0.5)
        self.B_proj = nn.Linear(d_in, d_state, bias=False)
        self.C_proj = nn.Linear(d_state, d_in, bias=False)

    def forward(self, x_seq: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x_seq shape: [batch, seq_len, d_in]
        B, T, D = x_seq.shape
        h = x_seq.new_zeros(B, self.d_state)
        y_list = []

        for t in range(T):
            x_t = x_seq[:, t, :]
            h = self.A_diag * h + self.B_proj(x_t)
            y_t = self.C_proj(h)
            y_list.append(y_t)

        y_out = torch.stack(y_list, dim=1)
        return y_out, h


def hybrid_buffer_bytes(layer_types: List[str], T: int, D: int,
                        d_state: int = 16, bytes_per_value: int = 2
                        ) -> List[Tuple[str, int, int]]:
    """Illustrative single-sequence ledger: (layer, state bytes, KV bytes)."""
    ledger = []
    for kind in layer_types:
        if kind == "SSM":
            state = d_state * D * bytes_per_value
            kv = 0
        elif kind == "Attention":
            state = 0
            kv = 2 * T * D * bytes_per_value
        elif kind == "MLP":
            state, kv = 0, 0
        else:
            raise ValueError(f"Unknown layer type: {kind}")
        ledger.append((kind, state, kv))
    return ledger


if __name__ == '__main__':
    # 1. Canonical scalar recurrence
    x = [2.0, 4.0, 6.0]
    h_result = run_scalar_recurrence(x, a=0.5, b=1.0, h0=0.0)
    print("Recurrence States:", h_result)
    assert h_result == [2.0, 5.0, 8.5]
    print("Canonical Source Math Verified: [2.0, 5.0, 8.5]")

    # 2. Deterministic vector recurrence (CPU, FP32)
    ssm = ToyVectorSSM(d_in=2, d_state=3)
    with torch.no_grad():
        ssm.B_proj.weight.copy_(torch.tensor([
            [1., 0.], [0., 1.], [1., 1.]
        ]))
        ssm.C_proj.weight.copy_(torch.tensor([
            [1., 0., 1.], [0., 1., 1.]
        ]))
        x_vec = torch.tensor([[[2., 0.], [4., 1.], [6., 2.]]])
        y, h_final = ssm(x_vec)
        y_short, h_short = ssm(x_vec[:, :1, :])

    print("Vector input / output / final state shapes:",
          tuple(x_vec.shape), tuple(y.shape), tuple(h_final.shape))
    print("Vector outputs:", y.tolist())
    print("Final vector state:", h_final.tolist())
    assert torch.allclose(y, torch.tensor([[[4., 2.], [11., 7.], [19.5, 13.5]]]))
    assert torch.allclose(h_final, torch.tensor([[8.5, 2.5, 11.]]))
    assert h_short.shape == h_final.shape == (1, 3)
    print("State tensor bytes at T=1 / T=3:",
          h_short.numel() * h_short.element_size(),
          h_final.numel() * h_final.element_size())
    print("Vector recurrence and fixed state shape: PASS")

    # 3. Canonical influence decay proof
    h_baseline = run_scalar_recurrence([2.0, 4.0, 6.0], a=0.5, b=1.0)[-1]
    h_perturbed = run_scalar_recurrence([3.0, 4.0, 6.0], a=0.5, b=1.0)[-1]
    delta = h_perturbed - h_baseline
    print(f"Perturbation Delta in h_3: {delta:.4f} (Theoretical: 0.25)")
    assert abs(delta - 0.25) < 1e-5
    print("Exponential Decay Arithmetic Verified: Delta = 0.25")

    # 4. Retention sweep: zero baseline, unit pulse at first token
    T = 50
    baseline = [0.0] * T
    perturbed = [1.0] + [0.0] * (T - 1)
    print("Retention sweep (T=50, first-token perturbation=1):")
    for a in [0.1, 0.5, 0.9, 0.99]:
        h_base = run_scalar_recurrence(baseline, a=a)[-1]
        h_pulse = run_scalar_recurrence(perturbed, a=a)[-1]
        measured = h_pulse - h_base
        theoretical = a ** (T - 1)
        assert abs(measured - theoretical) <= 1e-12 * abs(theoretical)
        print(f"a={a:.2f} measured={measured:.6e} theory={theoretical:.6e}")
    print("Retention sweep: PASS")

    # 5. Illustrative FP16 buffer arithmetic, not a measured GPU allocation
    T, D, L = 4096, 4096, 32
    kv_cache_bytes = 2 * L * T * D * 2
    ssm_state_bytes = L * 16 * D * 2
    print(f"Memory for T={T}: Attention KV Cache = {kv_cache_bytes / (1024**2):.1f} MiB, "
          f"SSM State = {ssm_state_bytes / (1024**2):.1f} MiB")
    assert kv_cache_bytes > ssm_state_bytes * 100
    print(f"SSM / KV buffer ratio: {100 * ssm_state_bytes / kv_cache_bytes:.4f}%")
    print("Memory Advantage Verified: SSM state consumes <1% of KV cache at T=4096.")

    # 6. Mock hybrid ledger: separate persistent sequence buffers
    layers = ["SSM", "SSM", "Attention", "MLP"]
    ledger = hybrid_buffer_bytes(layers, T, D)
    print("Hybrid ledger at T=4096 (MiB):")
    for i, (kind, state, kv) in enumerate(ledger, start=1):
        print(f"Layer {i} {kind}: state={state / (1024**2):.3f}, KV={kv / (1024**2):.3f}")
    print("Hybrid sequence-length sweep (MiB):")
    for length in [128, 4096, 16384]:
        ledger = hybrid_buffer_bytes(layers, length, D)
        state_total = sum(state for _, state, _ in ledger)
        kv_total = sum(kv for _, _, kv in ledger)
        assert state_total == 2 * 16 * D * 2
        assert kv_total == 2 * length * D * 2
        print(f"T={length}: state={state_total / (1024**2):.3f}, "
              f"KV={kv_total / (1024**2):.3f}, total={(state_total + kv_total) / (1024**2):.3f}")
    print("Hybrid buffer accounting: PASS")
    print("All checks passed.")
