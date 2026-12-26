# Deep Dive 12 — Efficient Training & Fine-Tuning

**LLM Academy | Inside the Code | CW-12**

Build a frozen-base LoRA layer; inspect adapter gradients; compare rank, parameter counts and optimizer moments; merge the adapter and demonstrate distillation.

## Start here

- [Lesson notes](docs/lesson_notes.md)
- [Original walkthrough and reference solution](solutions/cw12_efficient_fine_tuning.py)
- [Student exercise](exercises/cw12_efficient_fine_tuning_exercise.py)
- [Supplied expected output](docs/expected_output.txt)
- [Automated checks](tests/test_12.py)

## Run locally

Use Python 3.10+ from this episode directory. Install CPU PyTorch via the requirements file.

```powershell
python -m pip install -r requirements.txt
python solutions/cw12_efficient_fine_tuning.py
python -m unittest discover -s tests -v
```

Complete the TODO in `LoRALinear.forward`, then run:

```powershell
python tests/student_checks.py
```

The starter intentionally raises NotImplementedError until completed. The solution is byte-for-byte from the supplied ZIP; the original source is also preserved under docs. See [verification](docs/VERIFICATION.md) for actual execution status.

## Scope

CPU toy regression and distillation; optimizer-moment bytes are not total training memory.

Course code playlist: https://www.youtube.com/playlist?list=PLT_SjLfze8uY
