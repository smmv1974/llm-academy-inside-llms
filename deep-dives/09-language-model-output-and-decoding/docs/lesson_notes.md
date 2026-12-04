# Sampling Engine: Temperature, Top-k, Top-p and Constraints

## Learning goal
Understand seedable next-token sampling with temperature, top-k, top-p, repetition and allowed-token masking. This lab corresponds to LLM Academy — Inside the Code, lesson 09.

## Files
- `docs/extracted_original.py`: exact uploaded Python code (unaltered)
- `solutions/cw09_sampling_engine.py`: runnable reference implementation, with a source-identification header
- `exercises/cw09_sampling_engine_exercise.py`: learning version with targeted TODOs
- `tests/test_09.py`: automated checks of reference behavior
- `tests/student_checks.py`: tests that can be aimed at the exercise

## Coding challenges
1. Implement `sample_next_token` and explain its input, output and shape contract.

## Suggested walkthrough sequence
1. Review the imports and tensor shape comments in the solution.
2. Run the reference program and record its printed values.
3. Explain each tensor's dimensions, which axes are batch/time/head/feature, and why.
4. Implement the exercise TODOs without referring to the answer.
5. Run the student checks, then compare behavior with the solution.
6. Describe one limitation of the toy example relative to a production model.

## Technical scope
The tests check selected numerical and shape invariants; they are not model-quality benchmarks. Source code deliberately remains faithful to the uploaded walkthrough, including teaching approximations and limitations.
