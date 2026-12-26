# CW-19 — Context & Prompt Assembly

## Learning objectives
Build a priority-aware context packer; reserve output tokens; preserve mandatory blocks; drop optional evidence that cannot fit.

## Worked example
A 4096-token limit with a 512-token output reserve permits 3584 prompt tokens.

Review the supplied expected output beside the executable source. Numeric rounding may differ across PyTorch versions.

## Source-order walkthrough
- `Priority`: Inspect the implementation and its call sites.
- `ContextBlock`: Inspect the implementation and its call sites.
- `PriorityContextPacker`: Packs multi-source prompt components into a fixed token budget with priority preservation.

## Hands-on exercise
Implement `PriorityContextPacker.pack`: Separate mandatory and optional blocks, sort optional by priority, reject mandatory overflow and fit whole optional blocks within remaining prompt capacity.

Run the student checks. Predict the focused invariant before executing. Compare against the original reference only after attempting the exercise.

## Production boundary
Explicit example counts and a whitespace mock tokenizer; not a production tokenizer or security boundary.
