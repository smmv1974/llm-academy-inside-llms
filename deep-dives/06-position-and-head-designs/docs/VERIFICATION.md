# Verification — Position and Head Designs: RoPE, ALiBi, MHA/GQA/MQA

- Original source: `cw6_position_and_head_designs(1).py`
- Reference execution: PASS (exit 0)
- Automated reference checks: PASS (5 tests)
- Runtime: Python 3.13.5, installed PyTorch
- Important: student TODO implementation intentionally not completed.

## Reference program output

```text
CW-6 | Position and Head Designs | PyTorch reference lab

[02] RoPE: relative rotation
same position:        1.000000
key rotated 90 deg:   0.000000
both rotated 45 deg:  1.000000
both shifted +45 deg, relative 90 deg: 0.000000
joint-shift checks at 10, 100, 1000 radians: PASS

[03] ALiBi: causal score bias, sequence length 4, slope 0.5
tensor([[-0.000,   -inf,   -inf,   -inf],
        [-0.500, -0.000,   -inf,   -inf],
        [-1.000, -0.500, -0.000,   -inf],
        [-1.500, -1.000, -0.500, -0.000]])
past-token penalties and future-token mask: PASS

[04] Head layouts and explicit KV head mapping
MHA: Q heads=8, KV heads=8, mapping=[0, 1, 2, 3, 4, 5, 6, 7], output=(1, 8, 3, 2)
GQA: Q heads=8, KV heads=2, mapping=[0, 0, 0, 0, 1, 1, 1, 1], output=(1, 8, 3, 2)
MQA: Q heads=8, KV heads=1, mapping=[0, 0, 0, 0, 0, 0, 0, 0], output=(1, 8, 3, 2)
GQA explicit head-mapping equivalence: PASS

[05] Conventional FP16 KV cache: L=32, T=4096, D=128, B=1
MHA: 536,870,912 bytes = 512 MiB (100.0% of MHA)
GQA: 134,217,728 bytes = 128 MiB (25.0% of MHA)
MQA: 67,108,864 bytes = 64 MiB (12.5% of MHA)
GQA=1/4 and MQA=1/8 of MHA: PASS
batch 32, MHA theoretical cache: 16 GiB

[06] ALL CHECKS PASSED
RoPE/ALiBi = position methods; MHA/GQA/MQA = head layouts.
MLA uses compressed latent caching: do not apply H_kv ratios to MLA.
```

## Test output

```text
test_alibi (test_06.TestLesson.test_alibi) ... ok
test_cache (test_06.TestLesson.test_cache) ... ok
test_gqa (test_06.TestLesson.test_gqa) ... ok
test_rope_vector_length (test_06.TestLesson.test_rope_vector_length) ... ok
test_rotary_relative (test_06.TestLesson.test_rotary_relative) ... ok

----------------------------------------------------------------------
Ran 5 tests in 0.003s

OK
```
