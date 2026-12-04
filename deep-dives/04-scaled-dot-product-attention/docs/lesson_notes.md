# Lesson 04 — Scaled Dot-Product Attention

## Source and scope

Adapted from the uploaded `04-scaled_attention.py` (preserved byte-for-byte in `docs/extracted_original.py`). The reference solution adds shape checks and safer masking; the core numerical example is unchanged. This is a **NumPy teaching implementation**, not a PyTorch model or fused GPU kernel.

## Calculation explained

The attention mechanism is

`score(Q,K) = Q @ Kᵀ / sqrt(d_k)`

`A = softmax(score, axis=-1)`

`Y = A @ V`

Dimensions: Q `[B,T_q,d_k]`, K `[B,T_k,d_k]`, V `[B,T_k,d_v]` -> score and A `[B,T_q,T_k]` -> Y `[B,T_q,d_v]`.

### Exact source example

- Query: `[[1,0]]`; keys: `[[1,0],[0,1]]`; values: `[[2,0],[0,4]]`.
- Key dimension is **2**, so scale by `sqrt(2)`.
- Scores: `[1/sqrt(2), 0]` = `[0.7071, 0]`.
- Softmax weights: approximately `[0.66976155, 0.33023845]`.
- Weighted output: approximately `[1.3395231, 1.3209538]`.

**Important:** weights are *normalized attention allocations*, not probabilities that specific statements are factually true.

## What the code does

1. `stable_softmax`: subtract the maximum score before exponentiating to avoid overflow.
2. `scaled_dot_product_attention`: compute Q–K similarities; scale by `sqrt(d_k)`; optionally block disallowed keys; normalize across keys; and combine values.
3. The original `mask` uses **1 = allowed / 0 = blocked**. This is a teaching convention; real libraries differ in mask semantics.
4. The original source uses `-1e9` to mask scores. That works for the shown partially masked finite examples, but **a fully masked row can still normalize to a misleading distribution**. The enhanced solution rejects fully masked rows explicitly. It uses `-inf` only internally after validating there is an allowed key.

## Student exercises

- TODO 1: Implement stable softmax along the correct axis.
- TODO 2: Use `swapaxes(k, -1, -2)` and matrix multiplication to calculate scaled scores.
- TODO 3: Apply a key-visibility mask (carefully handle all-blocked rows).
- TODO 4: Normalize scores across the final axis.
- TODO 5: Multiply attention weights by V and return both arrays.

**Experiments:** Try changing the query, shuffling the key/value positions together, and using a lower-triangular causal mask. Explain why shuffling only the keys without their values changes the result.

## How to test

From the lesson folder:

```bash
python -m pip install -r requirements.txt
python solutions/scaled_attention.py
python -m unittest discover -s tests -p 'test_attention.py' -v
# After completing the exercise:
python tests/student_checks.py
```

## Boundaries

This lab does not implement learned Q/K/V projections, multi-head attention, a tokenizer or training; those are handled in other lessons. The code runs on CPU using NumPy.
