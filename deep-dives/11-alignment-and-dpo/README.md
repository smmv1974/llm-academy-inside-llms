# Deep Dive 11 — Alignment & DPO

**LLM Academy | Inside the Code | CW-11**

Implement preference-pair log odds and numerically stable DPO loss; audit the gradient direction; calculate response-only log probabilities and SFT loss.

## Start here

- [Lesson notes](docs/lesson_notes.md)
- [Original walkthrough and reference solution](solutions/alignment_dpo.py)
- [Student exercise](exercises/alignment_dpo_exercise.py)
- [Supplied expected output](docs/expected_output.txt)
- [Automated checks](tests/test_11.py)

## Run locally

Use Python 3.10+ from this episode directory. Install CPU PyTorch via the requirements file.

```powershell
python -m pip install -r requirements.txt
python solutions/alignment_dpo.py
python -m unittest discover -s tests -v
```

Complete the TODO in `compute_dpo_loss`, then run:

```powershell
python tests/student_checks.py
```

The starter intentionally raises NotImplementedError until completed. The solution is byte-for-byte from the supplied ZIP; the original source is also preserved under docs. See [verification](docs/VERIFICATION.md) for actual execution status.

## Scope

A toy log-probability exercise, not full RLHF or model training.

Course code playlist: https://www.youtube.com/playlist?list=PLT_SjLfze8uY
