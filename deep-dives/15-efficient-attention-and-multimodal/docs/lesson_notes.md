# CW-15 — Efficient Attention & Multimodal

## Learning objectives
Build full and sliding-window causal masks; project visual features into model dimension; concatenate vision and text; compare SDPA with a dense reference.

## Worked example
For T=8 and window=3 the reference counts are 36 full pairs and 21 local pairs.

Review the supplied expected output beside the executable source. Numeric rounding may differ across PyTorch versions.

## Source-order walkthrough
- `build_attention_masks`: Generates full causal mask and sliding-window causal mask.
- `MultimodalProjector`: Projects visual encoder patch features into LLM hidden dimension.

## Hands-on exercise
Implement `build_attention_masks`: Build a causal lower triangle and intersect it with the condition row minus column < window_size. Validate positive inputs.

Run the student checks. Predict the focused invariant before executing. Compare against the original reference only after attempting the exercise.

## Production boundary
A dense masked matrix is still dense; CPU SDPA does not prove CUDA FlashAttention execution.
