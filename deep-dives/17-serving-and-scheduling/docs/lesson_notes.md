# CW-17 — Serving & Scheduling

## Learning objectives
Implement block allocation and reference counts; compare static and continuous batching on the same synthetic workload; inspect TTFT, TPOT and scoped prefix reuse.

## Worked example
Three lengths [5,7,9] at block size 4 use 7 blocks, 28 slots and 7 unused slots.

Review the supplied expected output beside the executable source. Numeric rounding may differ across PyTorch versions.

## Source-order walkthrough
- `PhysicalBlockAllocator`: Inspect the implementation and its call sites.
- `calculate_paged_memory`: Inspect the implementation and its call sites.
- `Request`: Inspect the implementation and its call sites.
- `simulate`: One synthetic tick per iteration; prefill chunks of 16 tokens.
- `percentile`: Nearest-rank percentile (not interpolation).
- `summarize`: Inspect the implementation and its call sites.
- `prefix_cache_demo`: Separate demonstration: exact, full-block prefix reuse, scoped by model/tenant.
- `main`: Inspect the implementation and its call sites.

## Hands-on exercise
Implement `calculate_paged_memory`: Round each token length up to a number of blocks, sum the allocations and compute unused slots.

Run the student checks. Predict the focused invariant before executing. Compare against the original reference only after attempting the exercise.

## Production boundary
Synthetic iteration steps, not real milliseconds or a vLLM performance benchmark.
