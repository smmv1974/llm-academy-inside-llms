# Transformer Families: Encoder, Decoder and Cross-Attention

## Learning goal
Understand encoder/decoder visibility matrices, task heads and explicit cross-attention. This lab corresponds to LLM Academy — Inside the Code, lesson 08.

## Files
- `docs/extracted_original.py`: exact uploaded Python code (unaltered)
- `solutions/cw8_transformer_families.py`: runnable reference implementation, with a source-identification header
- `exercises/cw8_transformer_families_exercise.py`: learning version with targeted TODOs
- `tests/test_08.py`: automated checks of reference behavior
- `tests/student_checks.py`: tests that can be aimed at the exercise

## Coding challenges
1. Implement `TransformerFamilyDemo.get_visibility_masks` and explain its input, output and shape contract.
2. Implement `TransformerFamilyDemo.forward_encoder_cls` and explain its input, output and shape contract.
3. Implement `TransformerFamilyDemo.forward_decoder_lm` and explain its input, output and shape contract.
4. Implement `TransformerFamilyDemo.forward_cross_attention` and explain its input, output and shape contract.

## Suggested walkthrough sequence
1. Review the imports and tensor shape comments in the solution.
2. Run the reference program and record its printed values.
3. Explain each tensor's dimensions, which axes are batch/time/head/feature, and why.
4. Implement the exercise TODOs without referring to the answer.
5. Run the student checks, then compare behavior with the solution.
6. Describe one limitation of the toy example relative to a production model.

## Technical scope
The tests check selected numerical and shape invariants; they are not model-quality benchmarks. Source code deliberately remains faithful to the uploaded walkthrough, including teaching approximations and limitations.
