# Deep Dive 02 — Tokenizer Engineering

**LLM Academy | Inside the Code**

Build a character-based toy Byte-Pair Encoding (BPE) learner and subword tokenizer from scratch in Python. Companion to the masterclass **Build a Tokenizer Lab: BPE, Special Tokens and Context Cost**.

## Learning objectives

- Count adjacent symbol pairs weighted by corpus frequency.
- Apply non-overlapping merges and preserve word frequencies.
- Resolve ties deterministically and learn ordered merge rules.
- Segment unseen words and measure token counts.

## Prerequisites

Python 3.8+ and basic dictionaries, lists, tuples and loops. No third-party packages, GPU or API key required.

## Learning path

1. Read [lesson notes](docs/lesson_notes.md) and study the [PowerPoint companion](docs/tokenizer_engineering_companion.pptx).
2. Complete the TODOs in [the exercise](exercises/tokenizer_bpe_exercise.py).
3. Run the exercise and tests.
4. Compare your implementation with [the commented solution](solutions/tokenizer_bpe.py).

Run these commands from this episode folder:

```bash
python exercises/tokenizer_bpe_exercise.py
python solutions/tokenizer_bpe.py
python -m unittest discover -s tests -v
```

The unfinished exercise intentionally raises `NotImplementedError`. To test your implementation instead of the solution, run `BPE_TARGET=exercise python -m unittest discover -s tests -v` (macOS/Linux), or set `$env:BPE_TARGET="exercise"` in PowerShell before running the tests. Remove that environment variable to return to solution tests.

## Expected output

```text
Merge 1: ('l', 'o') (freq=3)
Merge 2: ('lo', 'w') (freq=3)
Tokenization of 'lowest': ['low', 'e', 's', 't'] (len=4)
```

## Scope

This lab returns subword strings, not numerical IDs. It does not implement byte-level handling, normalization, chat templates, a fixed base vocabulary or a production tokenizer. Watch the [Tokenizer Engineering masterclass on YouTube](https://www.youtube.com/watch?v=fc9l7iJbu7Y&list=PLT_SjLfze8uY&index=2).
