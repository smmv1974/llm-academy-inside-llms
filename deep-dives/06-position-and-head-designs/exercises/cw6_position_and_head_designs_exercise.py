# STUDENT EXERCISE — Position and Head Designs: RoPE, ALiBi, MHA/GQA/MQA
# Fill in the TODOs, then run tests/student_checks.py.
# Some demonstrations will fail until the required functions are complete.

"""CW-6 | Position and Head Designs: RoPE, ALiBi, MHA/GQA/MQA.

Run: python cw6_position_and_head_designs.py
Requirements: Python 3.10+, torch; CPU is sufficient.
This is an educational reference, not a fused production attention kernel.
"""

# 01 — Imports and reproducibility
import math
import torch


torch.manual_seed(6)
torch.set_printoptions(precision=3, sci_mode=False)


# 02 — Position: a 2D RoPE-style rotation using an explicit angle
# In a full RoPE implementation, the angle depends on token index AND
# a dimension-specific frequency schedule. Here we isolate the geometry.
def rotate_2d(x: torch.Tensor, angle_radians: float) -> torch.Tensor:
    # TODO: Implement rotate_2d. Follow the requirements in ../docs/lesson_notes.md
    raise NotImplementedError("Implement rotate_2d")


def rotary_score(q: torch.Tensor, k: torch.Tensor,
                 q_angle: float, k_angle: float) -> float:
    # TODO: Implement rotary_score. Follow the requirements in ../docs/lesson_notes.md
    raise NotImplementedError("Implement rotary_score")


def demo_rope() -> None:
    print("\n[02] RoPE: relative rotation")
    q = torch.tensor([1.0, 0.0], dtype=torch.float64)
    k = torch.tensor([1.0, 0.0], dtype=torch.float64)
    baseline = rotary_score(q, k, 0.0, 0.0)
    quarter_turn = rotary_score(q, k, 0.0, math.pi / 2)
    joint_shift = rotary_score(q, k, math.pi / 4, math.pi / 4)
    shifted_relative = rotary_score(q, k, math.pi / 4, 3 * math.pi / 4)
    print(f"same position:        {baseline:.6f}")
    print(f"key rotated 90 deg:   {quarter_turn:.6f}")
    print(f"both rotated 45 deg:  {joint_shift:.6f}")
    print(f"both shifted +45 deg, relative 90 deg: {shifted_relative:.6f}")
    assert math.isclose(baseline, 1.0, abs_tol=1e-10)
    assert math.isclose(quarter_turn, 0.0, abs_tol=1e-10)
    assert math.isclose(joint_shift, 1.0, abs_tol=1e-10)
    assert math.isclose(shifted_relative, 0.0, abs_tol=1e-10)
    for offset in (10, 100, 1000):
        assert math.isclose(rotary_score(q, k, float(offset),
                                        float(offset)), 1.0, abs_tol=1e-10)
    print("joint-shift checks at 10, 100, 1000 radians: PASS")


# 03 — Position: causal ALiBi-style distance penalty on attention scores
# The bias is added BEFORE softmax; the causal mask is a separate operation.
def alibi_causal_bias(seq_len: int, slope: float = 0.5) -> torch.Tensor:
    # TODO: Implement alibi_causal_bias. Follow the requirements in ../docs/lesson_notes.md
    raise NotImplementedError("Implement alibi_causal_bias")


def demo_alibi() -> None:
    print("\n[03] ALiBi: causal score bias, sequence length 4, slope 0.5")
    bias = alibi_causal_bias(seq_len=4, slope=0.5)
    print(bias)
    assert torch.allclose(bias[-1], torch.tensor([-1.5, -1.0, -0.5, 0.0]))
    assert torch.isneginf(bias[0, 1])
    print("past-token penalties and future-token mask: PASS")


# 04 — Head architecture: reshape [batch, head, time, head_dim]
# 8 query heads remain unchanged across MHA (8 KV), GQA (2 KV), MQA (1 KV).
def expand_gqa_kv(kv: torch.Tensor, num_q_heads: int) -> torch.Tensor:
    # TODO: Implement expand_gqa_kv. Follow the requirements in ../docs/lesson_notes.md
    raise NotImplementedError("Implement expand_gqa_kv")


def reference_attention(q: torch.Tensor, k: torch.Tensor,
                        v: torch.Tensor) -> torch.Tensor:
    # TODO: Implement reference_attention. Follow the requirements in ../docs/lesson_notes.md
    raise NotImplementedError("Implement reference_attention")


def demo_gqa() -> None:
    print("\n[04] Head layouts and explicit KV head mapping")
    b, hq, t, d = 1, 8, 3, 2
    q = torch.randn(b, hq, t, d)
    for name, hkv in (("MHA", 8), ("GQA", 2), ("MQA", 1)):
        k = torch.arange(hkv, dtype=torch.float32).view(1, hkv, 1, 1)
        k = k.expand(b, hkv, t, d).clone()
        v = k + 1.0
        expanded = expand_gqa_kv(k, hq)
        mapping = torch.arange(hkv).repeat_interleave(hq // hkv).tolist()
        out = reference_attention(q, k, v)
        # Explicit indexing matches materialized expansion.
        explicit = k[:, torch.tensor(mapping)]
        assert torch.equal(expanded, explicit)
        assert out.shape == (b, hq, t, d)
        print(f"{name}: Q heads={hq}, KV heads={hkv}, mapping={mapping}, "
              f"output={tuple(out.shape)}")
    print("GQA explicit head-mapping equivalence: PASS")


# 05 — KV cache: per-sequence FP16/BF16 storage, excluding metadata/overhead
# bytes = K and V (2) * dtype bytes (2) * layers * KV heads * time * dim
# For batch B, multiply the result by B.
def kv_cache_bytes(layers: int, kv_heads: int, tokens: int,
                   head_dim: int, dtype_bytes: int = 2,
                   batch_size: int = 1) -> int:
    # TODO: Implement kv_cache_bytes. Follow the requirements in ../docs/lesson_notes.md
    raise NotImplementedError("Implement kv_cache_bytes")


def demo_cache() -> None:
    print("\n[05] Conventional FP16 KV cache: L=32, T=4096, D=128, B=1")
    baseline = kv_cache_bytes(32, 8, 4096, 128)
    for name, hkv in (("MHA", 8), ("GQA", 2), ("MQA", 1)):
        count = kv_cache_bytes(32, hkv, 4096, 128)
        print(f"{name}: {count:,} bytes = {count / 2**20:.0f} MiB "
              f"({count / baseline:.1%} of MHA)")
    assert kv_cache_bytes(32, 2, 4096, 128) * 4 == baseline
    assert kv_cache_bytes(32, 1, 4096, 128) * 8 == baseline
    print("GQA=1/4 and MQA=1/8 of MHA: PASS")
    # Scale analytically instead of allocating >16 GiB in the teaching demo.
    print(f"batch 32, MHA theoretical cache: "
          f"{kv_cache_bytes(32, 8, 4096, 128, batch_size=32) / 2**30:.0f} GiB")


# 06 — Final checkpoint: different design axes, different trade-offs
if __name__ == "__main__":
    print("CW-6 | Position and Head Designs | PyTorch reference lab")
    demo_rope()
    demo_alibi()
    demo_gqa()
    demo_cache()
    print("\n[06] ALL CHECKS PASSED")
    print("RoPE/ALiBi = position methods; MHA/GQA/MQA = head layouts.")
    print("MLA uses compressed latent caching: do not apply H_kv ratios to MLA.")
