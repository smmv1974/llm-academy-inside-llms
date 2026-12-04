# Position and Head Designs: RoPE, ALiBi, MHA/GQA/MQA

## Learning goal
Understand 2D rotary positions, causal ALiBi biases, KV-head sharing and cache arithmetic. This lab corresponds to LLM Academy — Inside the Code, lesson 06.

## Files
- `docs/extracted_original.py`: exact uploaded Python code (unaltered)
- `solutions/cw6_position_and_head_designs.py`: runnable reference implementation, with a source-identification header
- `exercises/cw6_position_and_head_designs_exercise.py`: learning version with targeted TODOs
- `tests/test_06.py`: automated checks of reference behavior
- `tests/student_checks.py`: tests that can be aimed at the exercise

## Coding challenges
1. Implement `rotate_2d` and explain its input, output and shape contract.
2. Implement `rotary_score` and explain its input, output and shape contract.
3. Implement `alibi_causal_bias` and explain its input, output and shape contract.
4. Implement `expand_gqa_kv` and explain its input, output and shape contract.
5. Implement `reference_attention` and explain its input, output and shape contract.
6. Implement `kv_cache_bytes` and explain its input, output and shape contract.

## Suggested walkthrough sequence
1. Review the imports and tensor shape comments in the solution.
2. Run the reference program and record its printed values.
3. Explain each tensor's dimensions, which axes are batch/time/head/feature, and why.
4. Implement the exercise TODOs without referring to the answer.
5. Run the student checks, then compare behavior with the solution.
6. Describe one limitation of the toy example relative to a production model.

## Technical scope
The tests check selected numerical and shape invariants; they are not model-quality benchmarks. Source code deliberately remains faithful to the uploaded walkthrough, including teaching approximations and limitations.
