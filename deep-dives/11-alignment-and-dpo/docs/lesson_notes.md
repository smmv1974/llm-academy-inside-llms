# CW-11 — Alignment & DPO

## Learning objectives
Implement preference-pair log odds and numerically stable DPO loss; audit the gradient direction; calculate response-only log probabilities and SFT loss.

## Worked example
The canonical reference loss is 0.3133 for a margin of 2 and beta 0.5.

Review the supplied expected output beside the executable source. Numeric rounding may differ across PyTorch versions.

## Source-order walkthrough
- `compute_dpo_loss`: Computes pairwise DPO loss using numerically stable logsigmoid.
- `response_logps`: Inspect the implementation and its call sites.

## Hands-on exercise
Implement `compute_dpo_loss`: Calculate policy and reference log-ratios, scale their difference by beta, then use negative logsigmoid and return detached rewards.

Run the student checks. Predict the focused invariant before executing. Compare against the original reference only after attempting the exercise.

## Production boundary
A toy log-probability exercise, not full RLHF or model training.
