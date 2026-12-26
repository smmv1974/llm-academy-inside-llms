# Deep Dive 14 — State Space & Hybrid Models

**LLM Academy | Inside the Code | CW-14**

Trace scalar and vector state recurrence; measure influence decay; compare illustrative SSM state and attention KV-buffer accounting in hybrid stacks.

## Start here

- [Lesson notes](docs/lesson_notes.md)
- [Original walkthrough and reference solution](solutions/cw14_state_space_and_hybrid_models.py)
- [Student exercise](exercises/cw14_state_space_and_hybrid_models_exercise.py)
- [Supplied expected output](docs/expected_output.txt)
- [Automated checks](tests/test_14.py)

## Run locally

Use Python 3.10+ from this episode directory. Install CPU PyTorch via the requirements file.

```powershell
python -m pip install -r requirements.txt
python solutions/cw14_state_space_and_hybrid_models.py
python -m unittest discover -s tests -v
```

Complete the TODO in `run_scalar_recurrence`, then run:

```powershell
python tests/student_checks.py
```

The starter intentionally raises NotImplementedError until completed. The solution is byte-for-byte from the supplied ZIP; the original source is also preserved under docs. See [verification](docs/VERIFICATION.md) for actual execution status.

## Scope

Toy linear time-invariant recurrence; not a production Mamba or selective scan implementation.

Course code playlist: https://www.youtube.com/playlist?list=PLT_SjLfze8uY
