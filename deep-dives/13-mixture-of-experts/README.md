# Deep Dive 13 — Mixture of Experts

**LLM Academy | Inside the Code | CW-13**

Implement top-k routing, weighted expert aggregation and load histograms; compare balanced vs skewed dispatch against a dense reference.

## Start here

- [Lesson notes](docs/lesson_notes.md)
- [Original walkthrough and reference solution](solutions/cw13_mixture_of_experts.py)
- [Student exercise](exercises/cw13_mixture_of_experts_exercise.py)
- [Supplied expected output](docs/expected_output.txt)
- [Automated checks](tests/test_13.py)

## Run locally

Use Python 3.10+ from this episode directory. Install CPU PyTorch via the requirements file.

```powershell
python -m pip install -r requirements.txt
python solutions/cw13_mixture_of_experts.py
python -m unittest discover -s tests -v
```

Complete the TODO in `SparseMoELayer.forward`, then run:

```powershell
python tests/student_checks.py
```

The starter intentionally raises NotImplementedError until completed. The solution is byte-for-byte from the supplied ZIP; the original source is also preserved under docs. See [verification](docs/VERIFICATION.md) for actual execution status.

## Scope

Capacity overflow is diagnostic only; no real distributed expert parallelism or token dropping.

Course code playlist: https://www.youtube.com/playlist?list=PLT_SjLfze8uY
