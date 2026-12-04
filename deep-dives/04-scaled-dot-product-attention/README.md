# Inside the Code 04 — Scaled Dot-Product Attention from Scratch

**LLM Academy — Inside LLMs** | Code walkthrough companion to Deep Dive 04

This lesson implements scaled dot-product attention in **NumPy**: Q/K scores, scaling, stable softmax, visibility masking, and value-weighted output. The student exercise and reference solution are separated as in Lessons 01–03.

## Files

- `solutions/scaled_attention.py` — annotated, runnable reference implementation.
- `exercises/scaled_attention_exercise.py` — student TODOs, intentionally incomplete.
- `tests/test_attention.py` — reference regression tests.
- `tests/student_checks.py` — quick checks to run after completing TODOs.
- `docs/lesson_notes.md` — tensor dimensions, formulas, numerical output, and caveats.
- `docs/extracted_original.py` — exact supplied Python source (unmodified).

## Run

```powershell
python -m pip install -r requirements.txt
python solutions/scaled_attention.py
python -m unittest discover -s tests -p test_attention.py -v
# After implementing student TODOs:
python tests/student_checks.py
```

Expected output (approximately):

```text
Attention Weights: [0.66976155 0.33023845]
Contextual Output: [1.3395231 1.3209538]
Deep Dive 04 mathematical invariants verified successfully.
```

## Video and repository

- [Inside the Code playlist](https://www.youtube.com/playlist?list=PLT_SjLfze8uY)
- [GitHub repository](https://github.com/smmv1974/llm-academy-inside-llms)
- [Lesson folder after upload](https://github.com/smmv1974/llm-academy-inside-llms/tree/main/deep-dives/04-scaled-dot-product-attention)
- Individual Code Walkthrough 04 URL: _Add when published._

## Teaching note

The provided original uses `-1e9` for excluded keys. For valid, partially masked rows this is a common teaching shortcut, but an entirely masked row needs special handling. The commented solution rejects it rather than generating a spurious distribution.
