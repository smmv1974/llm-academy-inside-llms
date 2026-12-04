# Verification — Transformer Families: Encoder, Decoder and Cross-Attention

- Original source: `cw8_transformer_families(1).py`
- Reference execution: PASS (exit 0)
- Automated reference checks: PASS (4 tests)
- Runtime: Python 3.13.5, installed PyTorch
- Important: student TODO implementation intentionally not completed.

## Reference program output

```text
Encoder Visibility Mask Shape: torch.Size([5, 5])
Decoder Causal Mask Shape: torch.Size([3, 3])
Cross-Attention Mask Shape: torch.Size([3, 5])

Execution Shape Verification:
Classification Logits: torch.Size([1, 4]) (Expected: [1, 4])
LM Logits: torch.Size([1, 3, 50]) (Expected: [1, 3, 50])
Cross-Attention Score Matrix: torch.Size([1, 2, 3, 5]) (Expected: [1, 2, 3, 5])
Cross-Attention Output: torch.Size([1, 3, 16]) (Expected: [1, 3, 16])

All mathematical tensor invariants verified successfully.
```

## Test output

```text
test_cross_attention (test_08.TestLesson.test_cross_attention) ... ok
test_decoder_head (test_08.TestLesson.test_decoder_head) ... ok
test_encoder_head (test_08.TestLesson.test_encoder_head) ... ok
test_masks (test_08.TestLesson.test_masks) ... ok

----------------------------------------------------------------------
Ran 4 tests in 0.006s

OK
```
