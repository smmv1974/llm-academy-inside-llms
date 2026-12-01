# Deep Dive 03 — The Mathematics You Actually Need to Build an LLM

**LLM Academy · Inside the Code | PyTorch Code Walkthrough**

This lesson implements the **exact numerical demonstrations** in the uploaded Deep Dive 03 course source. It focuses on token embeddings, tensor shapes, matrix projections, ReLU, autograd, finite differences and one parameter update. It does **not** train a complete language model.

## Folder map

```text
03-neural-math-for-llms/
├── README.md
├── requirements.txt
├── exercises/
│   └── neural_math_for_llms_exercise.py       # student TODOs
├── solutions/
│   └── neural_math_for_llms.py                # commented walkthrough
├── tests/
│   ├── test_neural_math.py                    # reference & correctness checks
│   └── student_checks.py                     # optional exercise checks
└── docs/
    ├── lesson_notes.md                       # worked math and explanations
    └── extracted_original.py                 # source code, unmodified
```

## Requirements

Python 3.10+ and PyTorch. For installations, use the [official PyTorch setup page](https://pytorch.org/get-started/locally/) if you need specific GPU/CUDA support. CPU-only is sufficient.

```powershell
# From the lesson directory
python -m pip install -r requirements.txt
python solutions/neural_math_for_llms.py
python -m unittest discover -s tests -p 'test_neural_math.py' -v
```

The student exercise is intentionally incomplete. To check your own TODO solutions, run:

```powershell
python -m unittest discover -s tests -p 'student_checks.py' -v
```

Until you complete the TODOs, the student checks are expected to fail. This is deliberate.

## Expected reference output

```text
1. Embedding: input (1, 3) -> (1, 3, 4)
2. Linear projection: [[2.0, 3.0, 5.0]] (shape (1, 3))
3. ReLU composition: [0.0, 0.0, 9.0]
4. Autograd: loss=4.00, gradient=-8.00
   Finite difference gradient=-8.000000
   SGD step: w=1.8, new loss=0.16
All mathematical invariants and PyTorch tensor checks passed successfully.
```

## Study sequence

1. Watch the conceptual masterclass, then the code walkthrough.
2. Read `docs/lesson_notes.md` and compute the tiny matrix and gradient examples manually.
3. Run `solutions/neural_math_for_llms.py` while tracing each operation.
4. Implement the exercises and run the student tests.
5. Change one tensor dimension or learning rate, predict the impact, then execute again.

## Video and course links

- **Masterclass 03 — Neural Math:** [Watch on YouTube](https://youtu.be/Yie4SkKY2iA?si=f83gHDKxL4fknzxs).
- [Full masterclass playlist](https://www.youtube.com/playlist?list=PLFWwy9xrhjUg) (verify link before publishing)
- [Code repository](https://github.com/smmv1974/llm-academy-inside-llms)
- [Deep Dive 03 folder](https://github.com/smmv1974/llm-academy-inside-llms/tree/main/deep-dives/03-neural-math-for-llms) (available after push)
