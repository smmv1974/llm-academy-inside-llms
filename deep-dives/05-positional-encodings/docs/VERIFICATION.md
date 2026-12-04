# Verification — Positional Encodings: RoPE, ALiBi and GQA

- Original source: `cw5_positional_encodings_walkthrough(1).py`
- Reference execution: PASS (exit 0)
- Automated reference checks: PASS (5 tests)
- Runtime: Python 3.13.5, installed PyTorch
- Important: student TODO implementation intentionally not completed.

## Reference program output

```text

=================================================================
CW-5.1 | Why attention without position follows token permutations
=================================================================
Original token-feature shape: (3, 2)
Permutation: [2, 1, 0]
Permuted attention = reindexed original: True
Note: no positional signal and no causal mask in this experiment.

=================================================================
CW-5.2 | Absolute positional vectors are added to embeddings
=================================================================
Token embeddings:
 tensor([[1., 0.],
        [0., 1.]])
Position embeddings:
 tensor([[0.1000, 0.2000],
        [0.3000, 0.4000]])
Token + position:
 tensor([[1.1000, 0.2000],
        [0.3000, 1.4000]])

=================================================================
CW-5.3 | RoPE: compute angular frequencies
=================================================================
Complex factors shape: (4, 2)
Angular factors, first row: tensor([1.+0.j, 1.+0.j])

=================================================================
CW-5.4 | RoPE: Q/K rotation and relative-position invariance
=================================================================
Raw Q0·K1: 1.0000
Rotated Q0·K1 (90° separation): -0.0000
Shifted Q2·K3 (same separation): 0.0000
Same-position Q2·K2: 1.0000
RoPE output shape: (1, 1, 4, 2)

=================================================================
CW-5.5 | ALiBi: build bias, apply causal mask, softmax
=================================================================
ALiBi bias shape: (1, 4, 4)
Full bias matrix:
 tensor([[-0.0000, -0.0039, -0.0078, -0.0117],
        [-0.0039, -0.0000, -0.0039, -0.0078],
        [-0.0078, -0.0039, -0.0000, -0.0039],
        [-0.0117, -0.0078, -0.0039, -0.0000]])
Last-token causal attention weights: tensor([0.2485, 0.2495, 0.2505, 0.2515])
Causal row sums: tensor([[1.0000, 1.0000, 1.0000, 1.0000]])

=================================================================
CW-5.6 | GQA: expand 2 KV heads to serve 8 Query heads
=================================================================
KV before: (1, 2, 4, 8) KV after: (1, 8, 4, 8)
Expanded head -> original KV head: [0, 0, 0, 0, 1, 1, 1, 1]
Head-sharing checks: PASSED
Note: repeated tensors are for demonstration; do not store them in a GQA KV cache.

=================================================================
CW-5.7 | Conventional KV-cache memory: MHA versus GQA versus MQA
=================================================================
MHA: 8 KV heads -> 512 MiB
GQA: 2 KV heads -> 128 MiB
MQA: 1 KV heads -> 64 MiB
GQA saves 75%; MQA saves 87.5% versus the MHA KV-cache baseline.

ALL 7 WALKTHROUGH DEMOS PASSED
```

## Test output

```text
test_alibi (test_05.TestLesson.test_alibi) ... ok
test_gqa (test_05.TestLesson.test_gqa) ... ok
test_kv_cache (test_05.TestLesson.test_kv_cache) ... ok
test_rope_precompute (test_05.TestLesson.test_rope_precompute) ... ok
test_rope_rotation (test_05.TestLesson.test_rope_rotation) ... ok

----------------------------------------------------------------------
Ran 5 tests in 0.003s

OK
```
