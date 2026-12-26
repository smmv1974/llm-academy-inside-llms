# CW-12 — Efficient Training & Fine-Tuning

## Learning objectives
Build a frozen-base LoRA layer; inspect adapter gradients; compare rank, parameter counts and optimizer moments; merge the adapter and demonstrate distillation.

## Worked example
The supplied transcript shows 64 frozen and 32 trainable parameters for rank 2.

Review the supplied expected output beside the executable source. Numeric rounding may differ across PyTorch versions.

## Source-order walkthrough
- `LoRALinear`: Inspect the implementation and its call sites.
- `parameter_audit`: Inspect the implementation and its call sites.
- `gradient_demo`: Inspect the implementation and its call sites.
- `train_experiment`: Inspect the implementation and its call sites.
- `distillation_demo`: Inspect the implementation and its call sites.

## Hands-on exercise
Implement `LoRALinear.forward`: Add the scaled low-rank update x @ A @ B to the frozen linear layer output.

Run the student checks. Predict the focused invariant before executing. Compare against the original reference only after attempting the exercise.

## Production boundary
CPU toy regression and distillation; optimizer-moment bytes are not total training memory.
