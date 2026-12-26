# CW-18 — Inference Optimization

## Learning objectives
Compare packed weight storage; quantize and dequantize INT8 tensors; verify greedy drafts; simulate row-parallel projection; design an unrun benchmark matrix.

## Worked example
One billion FP16 weights have a theoretical payload of 2 GB, excluding overhead.

Review the supplied expected output beside the executable source. Numeric rounding may differ across PyTorch versions.

## Source-order walkthrough
- `weight_storage_bytes`: Inspect the implementation and its call sites.
- `storage_demo`: Inspect the implementation and its call sites.
- `symmetric_quantize_int8`: Inspect the implementation and its call sites.
- `dequantize_int8`: Inspect the implementation and its call sites.
- `quantization_demo`: Inspect the implementation and its call sites.
- `speculative_verify_greedy`: Inspect the implementation and its call sites.
- `speculation_demo`: Inspect the implementation and its call sites.
- `row_parallel_projection`: Inspect the implementation and its call sites.
- `ring_allreduce_bytes`: Inspect the implementation and its call sites.
- `parallelism_demo`: Inspect the implementation and its call sites.
- `speedup`: Inspect the implementation and its call sites.
- `benchmark_matrix`: Inspect the implementation and its call sites.
- `benchmark_demo`: Inspect the implementation and its call sites.

## Hands-on exercise
Implement `weight_storage_bytes`: Calculate ceil(n * bits / 8) using integer arithmetic.

Run the student checks. Predict the focused invariant before executing. Compare against the original reference only after attempting the exercise.

## Production boundary
No GPU kernels, real collectives or measured production speedups.
