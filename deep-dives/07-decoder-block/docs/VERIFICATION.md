# Verification — Decoder Block: RMSNorm, SwiGLU, Causal Attention and Weight Tying

- Original source: `7_decoder_block_walkthrough.py`
- Reference execution: PASS (exit 0)
- Automated reference checks: PASS (5 tests)
- Runtime: Python 3.13.5, installed PyTorch
- Important: student TODO implementation intentionally not completed.

## Reference program output

```text
RMSNorm([1, 3]): [0.447214, 1.341641]
Embeddings: (2, 5, 8)
After one block: (2, 5, 8)
Logits: (2, 5, 100)
Tied parameters: 2504
Untied parameters: 3304
Saved by tying: 800
Weights shared: True
Shared embedding gradient present: True
All trainable parameters received gradients: True
All checks passed.
```

## Test output

```text
test_causal_attention_shape (test_07.TestLesson.test_causal_attention_shape) ... ok
test_decoder_block (test_07.TestLesson.test_decoder_block) ... ok
test_rmsnorm (test_07.TestLesson.test_rmsnorm) ... ok
test_swiglu (test_07.TestLesson.test_swiglu) ... ok
test_tying (test_07.TestLesson.test_tying) ... ok

----------------------------------------------------------------------
Ran 5 tests in 0.011s

OK
```
