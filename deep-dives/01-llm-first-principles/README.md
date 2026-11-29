# Deep Dive 01 — Inside a Language Model: From Prediction to Generation

**Course:** LLM Academy — From First Principles to Production  
**Level:** Beginner  
**Source video:** [Watch on YouTube]((https://youtu.be/EW74o-zoHZw)/) *(replace this placeholder with the actual video URL after publishing)*  
**Python:** 3.9+; **dependencies:** standard library only

This lesson shows the core **autoregressive generation loop**:

```text
Current prefix ──> Lookup P(next token | prefix) ──> Select token
      ^                                             |
      |                                             v
      +───────────── Append non-EOS token <─────── Token
                                                    |
                                              EOS? Stop.
```

The probabilities are explicitly written in a toy transition table. There is **no trained LLM, tokenizer, transformer, logits calculation, API call, or external model download** in this exercise. The objective is to understand *how an autoregressive generator steps through a conditional distribution*, before replacing this table with a neural model later in the course.

## Files

| Path | Purpose |
| --- | --- |
| `exercises/autoregressive_generator_exercise.py` | Student starter file; required functions contain TODOs. |
| `solutions/autoregressive_generator.py` | Commented, runnable reference solution based on the source video code. |
| `tests/test_generator.py` | Checks for sampling, EOS, max-token limits, reproducibility and input validation. |
| `docs/lesson_notes.md` | Supporting explanation, probability example, tasks and limitations. |

## Quick start

From **this lesson's directory**:

```bash
# 1. Run the completed solution as shown in the code walkthrough.
python solutions/autoregressive_generator.py

# 2. Run automated tests against the solution.
python -m unittest discover -s tests -v

# 3. Work through the starter file and run it.
python exercises/autoregressive_generator_exercise.py
```

The starter file intentionally raises `NotImplementedError` until you complete its TODOs.

To test **your exercise** rather than the reference solution:

```bash
# Linux/macOS:
TEST_TARGET=exercise python -m unittest discover -s tests -v

# Windows PowerShell:
$env:TEST_TARGET = 'exercise'; python -m unittest discover -s tests -v
```

Remove/reset the `TEST_TARGET` environment variable when you want the tests to target the solution again.

## Verified reference behavior

With `greedy=True` the sequence of selected tokens is:

```text
Inside → the → Model → <EOS>
```

The *complete selected path* including `<EOS>` has likelihood:

```text
0.70 × 0.80 × 0.60 × 1.00 = 0.336
```

For the included reproducible stochastic run (`base_seed=101`) the selected tokens are:

```text
Inside → all → <EOS>
```

Path likelihood: `0.70 × 0.05 × 1.00 = 0.035`. The `all` branch has no explicit continuation in the toy table, so the implementation uses its documented `<EOS>` fallback. **This observed stochastic trace is different from the illustrative “Beyond” branch discussed in the source notes.** It is not an LLM prediction or a benchmark.

## Learning goals

1. Describe why output is generated one token at a time.
2. Distinguish a conditional distribution from the selected token.
3. Implement greedy and seeded stochastic selection.
4. Track prefix changes and stop on `<EOS>` or `max_tokens`.
5. Multiply conditional probabilities to calculate the likelihood of a chosen continuation.

## Video + GitHub workflow

1. Start the video with `docs/lesson_notes.md` and the diagram above.
2. Open `solutions/autoregressive_generator.py` during the code walkthrough.
3. Link this lesson folder from your YouTube description or pinned comment.
4. Ask viewers to start with `exercises/` and compare with `solutions/` afterward.
5. Add the real YouTube URL here once published; keep video assets on YouTube rather than committing large videos into Git.

## Accuracy note

The source lesson describes an illustrative conditional probability calculation `P(A|S)=0.60`, `P(B|S,A)=0.50`, so `P(A,B|S)=0.30`. That is a **different toy distribution** from the provided Python table; it is explained separately in `docs/lesson_notes.md`. Sequence likelihood is not a measure of factual correctness.
