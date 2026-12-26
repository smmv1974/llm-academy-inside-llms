# CW-14 — State Space & Hybrid Models

## Learning objectives
Trace scalar and vector state recurrence; measure influence decay; compare illustrative SSM state and attention KV-buffer accounting in hybrid stacks.

## Worked example
The supplied scalar example gives [2.0, 5.0, 8.5].

Review the supplied expected output beside the executable source. Numeric rounding may differ across PyTorch versions.

## Source-order walkthrough
- `run_scalar_recurrence`: Computes h_t = a * h_{t-1} + b * x_t.
- `ToyVectorSSM`: Modular vector state-space recurrence layer with fixed parameters.
- `hybrid_buffer_bytes`: Illustrative single-sequence ledger: (layer, state bytes, KV bytes).

## Hands-on exercise
Implement `run_scalar_recurrence`: Start with h0, iterate over x_seq and append a*h_previous + b*x to the states list.

Run the student checks. Predict the focused invariant before executing. Compare against the original reference only after attempting the exercise.

## Production boundary
Toy linear time-invariant recurrence; not a production Mamba or selective scan implementation.
