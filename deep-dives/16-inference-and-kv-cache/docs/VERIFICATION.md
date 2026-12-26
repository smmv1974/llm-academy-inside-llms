# Verification — CW-16

Script exit: 0; automated suite exit: 0; supplied transcript exact match (ignoring surrounding whitespace): False.

One floating-point difference: Decode 3 max_diff was 1.49e-07 rather than the supplied 1.79e-07; allclose remained True and the randomized audit passed.

Python 3.12.16; CPU PyTorch 2.16.0+cpu for PyTorch labs. Observed output is captured separately from the original supplied transcript. Floating-point differences and formatting may vary across versions.

```text
test_focused_invariant (test_16.LabTests.test_focused_invariant) ... ok
test_walkthrough (test_16.LabTests.test_walkthrough) ... ok

----------------------------------------------------------------------
Ran 2 tests in 3.677s

OK

```
