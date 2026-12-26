# CW-13 — Mixture of Experts

## Learning objectives
Implement top-k routing, weighted expert aggregation and load histograms; compare balanced vs skewed dispatch against a dense reference.

## Worked example
Eight tokens with top-k=2 give 16 assignments; balanced counts are [4, 4, 4, 4].

Review the supplied expected output beside the executable source. Numeric rounding may differ across PyTorch versions.

## Source-order walkthrough
- `ExpertMLP`: Individual Expert Feedforward Network.
- `SparseMoELayer`: Sparse Top-k Mixture of Experts Layer.

## Hands-on exercise
Implement `SparseMoELayer.forward`: Compute router logits, select top-k experts, normalize selected weights, dispatch tokens and accumulate weighted outputs and counts.

Run the student checks. Predict the focused invariant before executing. Compare against the original reference only after attempting the exercise.

## Production boundary
Capacity overflow is diagnostic only; no real distributed expert parallelism or token dropping.
