# CW-16 — Inference & KV Cache

## Learning objectives
Trace causal prefill and incremental decoding with RoPE; compare cached and uncached outputs; audit GQA/MHA/MQA cache sizes and score counts.

## Worked example
The provided 4K GQA sizing example is 512 MiB of raw K/V storage.

Review the supplied expected output beside the executable source. Numeric rounding may differ across PyTorch versions.

## Source-order walkthrough
- `CachedCausalAttention`: Inspect the implementation and its call sites.
- `kv_cache_bytes`: Inspect the implementation and its call sites.
- `memory_demo`: Inspect the implementation and its call sites.
- `equivalence_demo`: Inspect the implementation and its call sites.
- `randomized_audit`: Inspect the implementation and its call sites.
- `work_demo`: Inspect the implementation and its call sites.

## Hands-on exercise
Implement `kv_cache_bytes`: Multiply batch, sequence length, layers, KV heads, head dimension and bytes per element, including both K and V.

Run the student checks. Predict the focused invariant before executing. Compare against the original reference only after attempting the exercise.

## Production boundary
One-layer CPU model with theoretical payload accounting, not a latency or serving benchmark.
