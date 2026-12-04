# STUDENT EXERCISE — Positional Encodings: RoPE, ALiBi and GQA
# Fill in the TODOs, then run tests/student_checks.py.
# Some demonstrations will fail until the required functions are complete.

"""LLM Academy | Inside the Code | CW-5 Positional Encodings.

Run: python cw5_positional_encodings_walkthrough.py
Requires: pip install torch

Includes the three source-document functions (with validation and clearer
broadcasting), followed by runnable, deterministic teaching experiments.
No training, internet connection, or GPU is needed.
"""
import math
import torch
import torch.nn.functional as F


def heading(number: int, title: str) -> None:
    """Print a stable chapter divider for the code walkthrough."""
    print(f"\n{'=' * 65}\nCW-5.{number} | {title}\n{'=' * 65}")


def precompute_rope_cis(dim: int, end: int, theta: float = 10000.0) -> torch.Tensor:
    # TODO: Implement precompute_rope_cis. Follow the requirements in ../docs/lesson_notes.md
    raise NotImplementedError("Implement precompute_rope_cis")


def apply_rotary_emb(
    xq: torch.Tensor, xk: torch.Tensor, freqs_cis: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO: Implement apply_rotary_emb. Follow the requirements in ../docs/lesson_notes.md
    raise NotImplementedError("Implement apply_rotary_emb")


def build_alibi_bias(num_heads: int, seq_len: int) -> torch.Tensor:
    # TODO: Implement build_alibi_bias. Follow the requirements in ../docs/lesson_notes.md
    raise NotImplementedError("Implement build_alibi_bias")


def expand_kv_gqa(
    k: torch.Tensor, v: torch.Tensor, num_query_heads: int
) -> tuple[torch.Tensor, torch.Tensor]:
    # TODO: Implement expand_kv_gqa. Follow the requirements in ../docs/lesson_notes.md
    raise NotImplementedError("Implement expand_kv_gqa")


def kv_cache_mib(batch: int, tokens: int, layers: int, kv_heads: int,
                 head_dim: int, bytes_per_element: int = 2) -> float:
    # TODO: Implement kv_cache_mib. Follow the requirements in ../docs/lesson_notes.md
    raise NotImplementedError("Implement kv_cache_mib")


def demo_1_attention_without_position() -> None:
    heading(1, "Why attention without position follows token permutations")
    tokens = torch.tensor([[1., 0.], [0., 1.], [1., 1.]])
    permutation = torch.tensor([2, 1, 0])
    weights = torch.softmax(tokens @ tokens.T / math.sqrt(2), dim=-1)
    reordered = tokens[permutation]
    weights_reordered = torch.softmax(reordered @ reordered.T / math.sqrt(2), dim=-1)
    assert torch.allclose(weights_reordered, weights[permutation][:, permutation])
    print('Original token-feature shape:', tuple(tokens.shape))
    print('Permutation:', permutation.tolist())
    print('Permuted attention = reindexed original:', True)
    print('Note: no positional signal and no causal mask in this experiment.')


def demo_2_absolute_positions() -> None:
    heading(2, "Absolute positional vectors are added to embeddings")
    embedding = torch.tensor([[1., 0.], [0., 1.]])
    position = torch.tensor([[0.1, 0.2], [0.3, 0.4]])
    enriched = embedding + position
    print('Token embeddings:\n', embedding)
    print('Position embeddings:\n', position)
    print('Token + position:\n', enriched)
    assert torch.allclose(enriched, torch.tensor([[1.1, 0.2], [0.3, 1.4]]))


def demo_3_rope_precompute() -> None:
    heading(3, "RoPE: compute angular frequencies")
    rotations = precompute_rope_cis(dim=4, end=4)
    print('Complex factors shape:', tuple(rotations.shape))
    print('Angular factors, first row:', rotations[0])
    assert rotations.shape == (4, 2)
    assert torch.allclose(rotations[0].real, torch.ones(2))


def demo_4_rope_qk_and_translation() -> None:
    heading(4, "RoPE: Q/K rotation and relative-position invariance")
    # Real RoPE function demonstration: [B=1, H=1, T=4, D=2].
    q = torch.tensor([1., 0.]).repeat(4).reshape(1, 1, 4, 2)
    k = q.clone()
    phases = torch.tensor([0., math.pi / 2, math.pi, 3 * math.pi / 2])
    # theta = pi/2 here is a didactic angle grid, not the default RoPE grid.
    rotations = torch.polar(torch.ones(4, 1), phases[:, None])
    q_rot, k_rot = apply_rotary_emb(q, k, rotations)
    raw_dot = torch.dot(q[0, 0, 0], k[0, 0, 1]).item()
    relative_dot = torch.dot(q_rot[0, 0, 0], k_rot[0, 0, 1]).item()
    shifted_dot = torch.dot(q_rot[0, 0, 2], k_rot[0, 0, 3]).item()
    equal_dot = torch.dot(q_rot[0, 0, 2], k_rot[0, 0, 2]).item()
    assert abs(relative_dot) < 1e-6
    assert abs(relative_dot - shifted_dot) < 1e-6
    assert abs(equal_dot - 1.0) < 1e-6
    print(f'Raw Q0·K1: {raw_dot:.4f}')
    print(f'Rotated Q0·K1 (90° separation): {relative_dot:.4f}')
    print(f'Shifted Q2·K3 (same separation): {shifted_dot:.4f}')
    print(f'Same-position Q2·K2: {equal_dot:.4f}')
    print('RoPE output shape:', tuple(q_rot.shape))


def demo_5_alibi_bias_and_softmax() -> None:
    heading(5, "ALiBi: build bias, apply causal mask, softmax")
    bias = build_alibi_bias(num_heads=1, seq_len=4)
    causal_allowed = torch.tril(torch.ones(4, 4, dtype=torch.bool))
    base_scores = torch.zeros(1, 4, 4)  # fixed, illustrative raw dot-product scores
    masked_scores = (base_scores + bias).masked_fill(~causal_allowed[None], float('-inf'))
    weights = F.softmax(masked_scores, dim=-1)
    print('ALiBi bias shape:', tuple(bias.shape))
    print('Full bias matrix:\n', bias[0])
    print('Last-token causal attention weights:', weights[0, -1].round(decimals=4))
    assert bias[0, -1, 0] < bias[0, -1, 1] < bias[0, -1, 2] < bias[0, -1, 3]
    assert torch.allclose(weights.sum(dim=-1), torch.ones(1, 4))
    print('Causal row sums:', weights.sum(dim=-1))


def demo_6_gqa_heads() -> None:
    heading(6, "GQA: expand 2 KV heads to serve 8 Query heads")
    k = torch.arange(1, 1 + 1 * 2 * 4 * 8, dtype=torch.float32).reshape(1, 2, 4, 8)
    v = k + 1000
    k_expanded, v_expanded = expand_kv_gqa(k, v, num_query_heads=8)
    print('KV before:', tuple(k.shape), 'KV after:', tuple(k_expanded.shape))
    print('Expanded head -> original KV head:', [i // 4 for i in range(8)])
    assert k_expanded.shape == (1, 8, 4, 8)
    assert torch.equal(k_expanded[:, 0], k[:, 0])
    assert torch.equal(k_expanded[:, 3], k[:, 0])
    assert torch.equal(v_expanded[:, 4], v[:, 1])
    print('Head-sharing checks: PASSED')
    print('Note: repeated tensors are for demonstration; do not store them in a GQA KV cache.')


def demo_7_memory() -> None:
    heading(7, "Conventional KV-cache memory: MHA versus GQA versus MQA")
    for label, heads in [('MHA', 8), ('GQA', 2), ('MQA', 1)]:
        size = kv_cache_mib(batch=1, tokens=4096, layers=32,
                            kv_heads=heads, head_dim=128, bytes_per_element=2)
        print(f'{label}: {heads} KV heads -> {size:.0f} MiB')
    assert kv_cache_mib(1, 4096, 32, 8, 128) == 512
    assert kv_cache_mib(1, 4096, 32, 2, 128) == 128
    assert kv_cache_mib(1, 4096, 32, 1, 128) == 64
    print('GQA saves 75%; MQA saves 87.5% versus the MHA KV-cache baseline.')


def main() -> None:
    torch.manual_seed(7)
    torch.set_printoptions(precision=4, sci_mode=False)
    demo_1_attention_without_position()
    demo_2_absolute_positions()
    demo_3_rope_precompute()
    demo_4_rope_qk_and_translation()
    demo_5_alibi_bias_and_softmax()
    demo_6_gqa_heads()
    demo_7_memory()
    print('\nALL 7 WALKTHROUGH DEMOS PASSED')


if __name__ == '__main__':
    main()
