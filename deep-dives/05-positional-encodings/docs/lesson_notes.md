# Positional Encodings: RoPE, ALiBi and GQA

## Learning goal
Understand seven runnable experiments on permutation, absolute positions, RoPE, ALiBi, grouped-query attention and cache sizing. This lab corresponds to LLM Academy — Inside the Code, lesson 05.

## Files
- `docs/extracted_original.py`: exact uploaded Python code (unaltered)
- `solutions/cw5_positional_encodings_walkthrough.py`: runnable reference implementation, with a source-identification header
- `exercises/cw5_positional_encodings_walkthrough_exercise.py`: learning version with targeted TODOs
- `tests/test_05.py`: automated checks of reference behavior
- `tests/student_checks.py`: tests that can be aimed at the exercise

## Coding challenges
1. Implement `precompute_rope_cis` and explain its input, output and shape contract.
2. Implement `apply_rotary_emb` and explain its input, output and shape contract.
3. Implement `build_alibi_bias` and explain its input, output and shape contract.
4. Implement `expand_kv_gqa` and explain its input, output and shape contract.
5. Implement `kv_cache_mib` and explain its input, output and shape contract.

## Suggested walkthrough sequence
1. Review the imports and tensor shape comments in the solution.
2. Run the reference program and record its printed values.
3. Explain each tensor's dimensions, which axes are batch/time/head/feature, and why.
4. Implement the exercise TODOs without referring to the answer.
5. Run the student checks, then compare behavior with the solution.
6. Describe one limitation of the toy example relative to a production model.

## Technical scope
The tests check selected numerical and shape invariants; they are not model-quality benchmarks. Source code deliberately remains faithful to the uploaded walkthrough, including teaching approximations and limitations.
