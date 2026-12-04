# Decoder Block: RMSNorm, SwiGLU, Causal Attention and Weight Tying

## Learning goal
Understand a two-layer pre-norm transformer with tied embeddings and vocabulary projection. This lab corresponds to LLM Academy — Inside the Code, lesson 07.

## Files
- `docs/extracted_original.py`: exact uploaded Python code (unaltered)
- `solutions/decoder_block_walkthrough.py`: runnable reference implementation, with a source-identification header
- `exercises/decoder_block_walkthrough_exercise.py`: learning version with targeted TODOs
- `tests/test_07.py`: automated checks of reference behavior
- `tests/student_checks.py`: tests that can be aimed at the exercise

## Coding challenges
1. Implement `RMSNorm.forward` and explain its input, output and shape contract.
2. Implement `SwiGLUMLP.forward` and explain its input, output and shape contract.
3. Implement `CausalSelfAttention.forward` and explain its input, output and shape contract.
4. Implement `TransformerDecoderBlock.forward` and explain its input, output and shape contract.
5. Implement `ToyDecoderLM.forward` and explain its input, output and shape contract.

## Suggested walkthrough sequence
1. Review the imports and tensor shape comments in the solution.
2. Run the reference program and record its printed values.
3. Explain each tensor's dimensions, which axes are batch/time/head/feature, and why.
4. Implement the exercise TODOs without referring to the answer.
5. Run the student checks, then compare behavior with the solution.
6. Describe one limitation of the toy example relative to a production model.

## Technical scope
The tests check selected numerical and shape invariants; they are not model-quality benchmarks. Source code deliberately remains faithful to the uploaded walkthrough, including teaching approximations and limitations.
