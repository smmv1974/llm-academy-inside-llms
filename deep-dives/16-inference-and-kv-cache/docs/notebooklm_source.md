# LLM ACADEMY — INSIDE THE CODE
## CW-16: Building a KV Cache & Incremental Decoder in PyTorch

This is the authoritative code-first source for the Developer Companion to Deep Dive 16. The video should trace the following complete program from imports to main, showing actual code and recorded execution, not recreate the original lecture. Adapted from Section 11 of topic_16_llm_deep_dive_16_inference_and_kv_cache.md. Additions: adjacent-pair RoPE at absolute positions, offset-aware causal mask, compact cache validation, per-step and chunk equivalence, memory sweep, randomized audit and theoretical score counts.

## Complete runnable Python source

```python
"""LLM ACADEMY | CW-16: Cache-aware causal attention in PyTorch.
A one-layer educational lab, not a complete language model or serving engine.
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple


class CachedCausalAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int, num_kv_heads: int):
        super().__init__()
        assert d_model % num_heads == 0
        assert num_heads % num_kv_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = d_model // num_heads
        self.num_queries_per_kv = num_heads // num_kv_heads
        assert self.head_dim % 2 == 0  # RoPE rotates pairs
        kv_width = num_kv_heads * self.head_dim
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, kv_width, bias=False)
        self.v_proj = nn.Linear(d_model, kv_width, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

    def apply_rope(self, x, start_pos):
        # Adjacent pairs are rotated at absolute token positions.
        D = self.head_dim
        positions = torch.arange(start_pos, start_pos + x.size(2), device=x.device)
        inv_freq = 10000.0 ** (-torch.arange(0, D, 2, device=x.device).float() / D)
        angles = positions.float()[:, None] * inv_freq[None, :]
        cos, sin = angles.cos().to(x.dtype), angles.sin().to(x.dtype)
        even, odd = x[..., 0::2], x[..., 1::2]
        return torch.stack((even * cos - odd * sin,
                            even * sin + odd * cos), dim=-1).flatten(-2)

    def forward(self, x: torch.Tensor,
                kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
                start_pos: int = 0):
        B, seq_len, _ = x.shape
        # Project only the tokens supplied in this call.
        q = self.q_proj(x).view(B, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(B, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(B, seq_len, self.num_kv_heads, self.head_dim).transpose(1, 2)
        q = self.apply_rope(q, start_pos)
        k = self.apply_rope(k, start_pos)

        # Cache management: append new, already rotated keys and unrotated values.
        past_len = 0 if kv_cache is None else kv_cache[0].size(2)
        assert start_pos == past_len  # contiguous cache, no eviction
        if kv_cache is not None:
            cached_k, cached_v = kv_cache
            k = torch.cat([cached_k, k], dim=2)
            v = torch.cat([cached_v, v], dim=2)
        new_kv_cache = (k, v)

        # Expand for educational GQA attention; store only compact K/V.
        total_seq_len = k.size(2)
        if self.num_queries_per_kv > 1:
            k_expanded = k.repeat_interleave(self.num_queries_per_kv, dim=1)
            v_expanded = v.repeat_interleave(self.num_queries_per_kv, dim=1)
        else:
            k_expanded, v_expanded = k, v
        scores = torch.matmul(q, k_expanded.transpose(-2, -1)) / math.sqrt(self.head_dim)

        # Offset-aware causal mask: also works for multi-token cached chunks.
        if seq_len > 1:
            query_pos = torch.arange(start_pos, start_pos + seq_len, device=x.device)
            key_pos = torch.arange(total_seq_len, device=x.device)
            future = key_pos[None, :] > query_pos[:, None]
            scores = scores.masked_fill(future, float('-inf'))
        # One-token decode can see every available key; no mask needed here.
        probs = F.softmax(scores, dim=-1)
        output = torch.matmul(probs, v_expanded)
        output = output.transpose(1, 2).contiguous().view(B, seq_len, self.d_model)
        return self.out_proj(output), new_kv_cache


def kv_cache_bytes(B, T, L, H_kv, D, bytes_per_elem):
    return 2 * B * T * L * H_kv * D * bytes_per_elem


def memory_demo():
    print('\n=== Raw KV cache sizing (theoretical) ===')
    raw_bytes = kv_cache_bytes(1, 4096, 32, 8, 128, 2)
    print(f'4K GQA: {raw_bytes:,} bytes = {raw_bytes / 2**20:.1f} MiB')
    assert raw_bytes == 536_870_912
    for T in (4096, 8192):
        for name, H_kv in [('MHA', 32), ('GQA', 8), ('MQA', 1)]:
            size = kv_cache_bytes(1, T, 32, H_kv, 128, 2)
            print(f'T={T} {name:3} H_kv={H_kv:2}: {size / 2**20:7.1f} MiB')
    assert kv_cache_bytes(1, 8192, 32, 8, 128, 2) == 2 * raw_bytes


@torch.inference_mode()
def equivalence_demo():
    print('\n=== Prefill / decode equivalence (CPU FP32) ===')
    attn = CachedCausalAttention(128, 4, 2).eval()
    prompt = torch.randn(1, 5, 128)
    next_tokens = [torch.randn(1, 1, 128) for _ in range(3)]
    full_sequence = torch.cat([prompt] + next_tokens, dim=1)
    uncached_out, _ = attn(full_sequence)
    prefill_out, cache = attn(prompt)
    assert torch.allclose(prefill_out, uncached_out[:, :5], atol=1e-5, rtol=1e-5)
    print(f'Prefill: K/V shape={list(cache[0].shape)}; K/V length=5')
    curr_pos = prompt.size(1)
    for i, token in enumerate(next_tokens, 1):
        previous_k, previous_v = cache
        step_out, cache = attn(token, kv_cache=cache, start_pos=curr_pos)
        # Compare to actual full-prefix recomputation, using the same weights.
        prefix_out, _ = attn(full_sequence[:, :curr_pos + 1])
        expected = prefix_out[:, -1:, :]
        max_diff = (expected - step_out).abs().max().item()
        passed = torch.allclose(expected, step_out, atol=1e-5, rtol=1e-5)
        assert passed
        assert torch.equal(previous_k, cache[0][:, :, :curr_pos])
        assert torch.equal(previous_v, cache[1][:, :, :curr_pos])
        print(f'Decode {i}: pos={curr_pos}; K/V length={cache[0].size(2)}; '
              f'max_diff={max_diff:.2e}; allclose={passed}')
        curr_pos += 1
    final_cache_bytes = sum(t.numel() * t.element_size() for t in cache)
    print(f'Final K/V shape={list(cache[0].shape)}; raw bytes={final_cache_bytes:,}')
    # Extra check: process the same three new vectors as a cached chunk.
    _, prompt_cache = attn(prompt)
    chunk_out, _ = attn(full_sequence[:, 5:], prompt_cache, start_pos=5)
    assert torch.allclose(chunk_out, uncached_out[:, 5:], atol=1e-5, rtol=1e-5)
    print('Cached multi-token chunk: PASS')
    print('All incremental attention outputs match within tolerance.')


@torch.inference_mode()
def randomized_audit():
    print('\n=== Randomized audit ===')
    for case in range(100):
        H_kv = (4, 2, 1)[case % 3]
        T = 1 + case % 16
        attn = CachedCausalAttention(128, 4, H_kv).eval()
        x = torch.randn(1, T + 3, 128)
        _, cache = attn(x[:, :T])
        for pos in range(T, T + 3):
            step, cache = attn(x[:, pos:pos + 1], cache, start_pos=pos)
            ref, _ = attn(x[:, :pos + 1])
            assert torch.allclose(step, ref[:, -1:], atol=1e-5, rtol=1e-5)
    print('100 randomized prefixes / 300 decode steps: PASS')


def work_demo():
    print('\n=== Theoretical attention score counts per new-token step ===')
    print('T = total prefix length including current token; counts per query head')
    for T in (16, 64, 256, 1024):
        print(f'T={T:4}: uncached={T*T:9,}; cached={T:5,}')
    print('Counts for dense score matrices, not measured latency or FLOPs.')


if __name__ == '__main__':
    torch.set_num_threads(1)
    torch.manual_seed(42)
    memory_demo()
    equivalence_demo()
    randomized_audit()
    work_demo()
```

## Recorded terminal execution

Executed successfully on CPU with PyTorch 2.10.0+cpu, FP32 for the attention lab. The separate memory calculation is theoretical BF16. Last-bit differences can vary across environments.

```text
$ python cw16_inference_and_kv_cache.py

=== Raw KV cache sizing (theoretical) ===
4K GQA: 536,870,912 bytes = 512.0 MiB
T=4096 MHA H_kv=32:  2048.0 MiB
T=4096 GQA H_kv= 8:   512.0 MiB
T=4096 MQA H_kv= 1:    64.0 MiB
T=8192 MHA H_kv=32:  4096.0 MiB
T=8192 GQA H_kv= 8:  1024.0 MiB
T=8192 MQA H_kv= 1:   128.0 MiB

=== Prefill / decode equivalence (CPU FP32) ===
Prefill: K/V shape=[1, 2, 5, 32]; K/V length=5
Decode 1: pos=5; K/V length=6; max_diff=2.09e-07; allclose=True
Decode 2: pos=6; K/V length=7; max_diff=1.79e-07; allclose=True
Decode 3: pos=7; K/V length=8; max_diff=1.79e-07; allclose=True
Final K/V shape=[1, 2, 8, 32]; raw bytes=4,096
Cached multi-token chunk: PASS
All incremental attention outputs match within tolerance.

=== Randomized audit ===
100 randomized prefixes / 300 decode steps: PASS

=== Theoretical attention score counts per new-token step ===
T = total prefix length including current token; counts per query head
T=  16: uncached=      256; cached=   16
T=  64: uncached=    4,096; cached=   64
T= 256: uncached=   65,536; cached=  256
T=1024: uncached=1,048,576; cached=1,024
Counts for dense score matrices, not measured latency or FLOPs.
```

## Tensor trace reference

| Stage | Q | Compact K and V (each) | Scores | Attention output |
|---|---|---|---|---|
| Prefill | [1,4,5,32] | [1,2,5,32] | [1,4,5,5] | [1,5,128] |
| Decode 1 | [1,4,1,32] | [1,2,6,32] | [1,4,1,6] | [1,1,128] |
| Decode 2 | [1,4,1,32] | [1,2,7,32] | [1,4,1,7] | [1,1,128] |
| Decode 3 | [1,4,1,32] | [1,2,8,32] | [1,4,1,8] | [1,1,128] |

Only the new Q and K are rotated. Compact K/V is cached before temporary GQA expansion. Cached keys already have RoPE applied. The mask blocks future positions before softmax.

## Scope and limitations

This is a one-layer attention lab, not a complete text-generating model. Inputs are predetermined random hidden-state vectors; outputs are attention representations, not logits. `torch.cat` copies existing cache data and `repeat_interleave` materializes temporary head copies. These are educational choices, not production optimizations. Numerical equivalence means within tolerance, not bitwise identity. 100 randomized prefixes with 300 decode steps passed in this run, not a proof for all inputs. No GPU timing or VRAM profiling was run; work counts are theoretical dense attention score entries per query head per step. Raw BF16 cache sizing excludes weights, workspaces, metadata and allocator overhead. Prefill often uses compute efficiently and decode is frequently bandwidth-bound, but the actual bottleneck depends on workload and hardware. A KV cache is inference state, not persistent user memory; eligible prefixes can be retained by serving engines.
