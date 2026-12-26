"""LLM ACADEMY — Inside the Code | CW-18
CPU lab: quantization, greedy verification, tensor sharding and benchmark design.
No model downloads, GPU kernels or real distributed collectives are executed.
"""
import math
from typing import List, Tuple
import torch


# 1. Weight storage (decimal GB; not peak VRAM)
def weight_storage_bytes(n: int, bits: int) -> int:
    # TODO: Calculate ceil(n * bits / 8) using integer arithmetic.
    raise NotImplementedError("Implement weight_storage_bytes")


def storage_demo():
    n = 10**9
    for name, bits in [('FP16', 16), ('INT8', 8), ('INT4', 4)]:
        size = weight_storage_bytes(n, bits)
        print(f'{name}: {size / 1e9:.3f} GB')
    # Illustrative packed INT4 layout: one FP16 scale per 128 weights.
    metadata = math.ceil(n / 128) * 2
    packed = weight_storage_bytes(n, 4)
    print(f'INT4 scales: {metadata / 1e6:.3f} MB')
    print(f'INT4 payload + scales: {(packed + metadata) / 1e9:.6f} GB')
    assert weight_storage_bytes(n, 16) == 2_000_000_000
    assert packed == 500_000_000


# 2. Symmetric per-tensor INT8 quantization (source algorithm)
def symmetric_quantize_int8(tensor: torch.Tensor) -> Tuple[torch.Tensor, float]:
    max_val = tensor.abs().max().item()
    if max_val == 0.0:
        return torch.zeros_like(tensor, dtype=torch.int8), 1.0
    scale = max_val / 127.0
    q_tensor = torch.clamp(
        torch.round(tensor / scale), -128, 127
    ).to(torch.int8)
    return q_tensor, scale


def dequantize_int8(q_tensor: torch.Tensor, scale: float) -> torch.Tensor:
    return q_tensor.to(torch.float32) * scale


def quantization_demo():
    weights = torch.tensor([-1., -0.5, 0., 0.5, 1.])
    q_weights, scale = symmetric_quantize_int8(weights)
    reconstructed = dequantize_int8(q_weights, scale)
    mean_error = (weights - reconstructed).abs().mean().item()
    print(f'Scale: {scale:.6f}')
    print('INT8:', q_weights.tolist())
    print('Reconstructed:', [round(v, 6) for v in reconstructed.tolist()])
    print(f'Toy mean absolute error: {mean_error:.6f}')
    print(f'Payload bytes: {weights.numel() * weights.element_size()} -> '
          f'{q_weights.numel() * q_weights.element_size()} (metadata excluded)')
    assert mean_error < 0.02
    assert q_weights.tolist() == [-127, -64, 0, 64, 127]
    zero_q, zero_scale = symmetric_quantize_int8(torch.zeros(3))
    assert zero_scale == 1.0 and torch.count_nonzero(zero_q).item() == 0

    # Original source's seeded reconstruction-error check.
    torch.manual_seed(42)
    weights = torch.randn(1000, 1000)
    q_weights, scale = symmetric_quantize_int8(weights)
    reconstructed = dequantize_int8(q_weights, scale)
    mean_error = (weights - reconstructed).abs().mean().item()
    print(f'1M weights mean absolute error: {mean_error:.4f}')
    assert mean_error < 0.02


# 3. Greedy speculative verification (predictions are precomputed toy inputs)
def speculative_verify_greedy(draft_tokens: List[str],
                              target_predictions: List[str]) -> Tuple[List[str], int]:
    if len(target_predictions) not in (len(draft_tokens), len(draft_tokens) + 1):
        raise ValueError('Need K aligned target predictions or K+1 with bonus.')
    emitted_tokens = []
    for d_tok, t_tok in zip(draft_tokens, target_predictions):
        if d_tok == t_tok:
            emitted_tokens.append(d_tok)
        else:
            emitted_tokens.append(t_tok)
            break  # later draft tokens depend on the rejected prefix
    else:
        if len(target_predictions) > len(draft_tokens):
            emitted_tokens.append(target_predictions[len(draft_tokens)])
    return emitted_tokens, len(emitted_tokens)


def speculation_demo():
    draft = ['A', 'B', 'C']
    target = ['A', 'B', 'D']
    emitted, count = speculative_verify_greedy(draft, target)
    print(f'Draft: {draft}; target: {target}')
    print(f'Emitted: {emitted}; count: {count}')
    print('Accepted draft tokens: 2/3; replacement: D')
    assert emitted == ['A', 'B', 'D'] and count == 3
    bonus = speculative_verify_greedy(draft, ['A', 'B', 'C', 'E'])
    print(f'All match + bonus: {bonus}')
    assert bonus == (['A', 'B', 'C', 'E'], 4)
    first = speculative_verify_greedy(draft, ['X', 'B', 'C'])
    print(f'First mismatch: {first}')
    assert first == (['X'], 1)


# 4. CPU simulation of a row-parallel projection, using X @ W convention.
def row_parallel_projection(x: torch.Tensor, w: torch.Tensor, ranks: int):
    x_shards = x.chunk(ranks, dim=-1)
    w_shards = w.chunk(ranks, dim=0)
    partials = [a @ b for a, b in zip(x_shards, w_shards)]
    reduced = torch.stack(partials).sum(dim=0)  # simulates sum All-Reduce
    return partials, reduced


def ring_allreduce_bytes(batch: int, hidden: int, ranks: int,
                         bytes_per_element: int = 2) -> float:
    # Bytes sent PER RANK, per ring All-Reduce (one decode step).
    payload = batch * hidden * bytes_per_element
    return 2 * (ranks - 1) / ranks * payload


def parallelism_demo():
    x = torch.tensor([[1., 2., 3., 4.]])
    w = torch.tensor([[1., 0.], [0., 1.], [2., 0.], [0., 2.]])
    baseline = x @ w
    partials, reduced = row_parallel_projection(x, w, ranks=2)
    print(f'Rank 0 partial: {partials[0].tolist()}')
    print(f'Rank 1 partial: {partials[1].tolist()}')
    print(f'Sum: {reduced.tolist()}; baseline: {baseline.tolist()}')
    torch.testing.assert_close(reduced, baseline)
    for batch in (1, 32):
        per_collective = ring_allreduce_bytes(batch, hidden=4096, ranks=2)
        # Conventional TP layer: attention output and MLP down projections.
        per_layer = 2 * per_collective
        print(f'B={batch}: {per_collective:,.0f} B/rank/collective; '
              f'{per_layer:,.0f} B/rank/layer/decode step')
    assert ring_allreduce_bytes(1, 4096, 2) == 8192


# 5. Speedup arithmetic and controlled benchmark template (no invented data)
def speedup(baseline_ms: float, optimized_ms: float) -> float:
    if baseline_ms <= 0 or optimized_ms <= 0:
        raise ValueError('Both timings must be positive.')
    return baseline_ms / optimized_ms


def benchmark_matrix():
    return [dict(precision=p, batch=b, peak_vram_gb=None, ttft_ms=None,
                 decode_tokens_s=None, task_accuracy=None, status='UNRUN')
            for p in ('FP16', 'INT8', 'INT4') for b in (1, 32)]


def benchmark_demo():
    # Illustrative arithmetic only; these times were NOT measured.
    ratio = speedup(120, 80)
    print(f'Illustrative timing ratio (120/80 ms): {ratio:.2f}x')
    assert ratio == 1.5
    print('Precision | B | Peak VRAM | TTFT | Decode tok/s | Accuracy | Status')
    for row in benchmark_matrix():
        print(f"{row['precision']:>9} | {row['batch']:>2} | "
              'N/A | N/A | N/A | N/A | UNRUN')


if __name__ == '__main__':
    for name, demo in [('1. WEIGHT STORAGE', storage_demo),
                       ('2. INT8 QUANTIZATION', quantization_demo),
                       ('3. GREEDY SPECULATION', speculation_demo),
                       ('4. TENSOR PARALLELISM', parallelism_demo),
                       ('5. BENCHMARK DESIGN', benchmark_demo)]:
        print(f'\n=== {name} ===')
        demo()
    print('\nALL LAB CHECKS PASSED (CPU toy tests; GPU benchmarks UNRUN).')
