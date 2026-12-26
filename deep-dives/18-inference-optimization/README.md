# Deep Dive 18 — Inference Optimization

**LLM Academy | Inside the Code | CW-18**

Compare packed weight storage; quantize and dequantize INT8 tensors; verify greedy drafts; simulate row-parallel projection; design an unrun benchmark matrix.

## Start here

- [Lesson notes](docs/lesson_notes.md)
- [Original walkthrough and reference solution](solutions/cw18_inference_optimization.py)
- [Student exercise](exercises/cw18_inference_optimization_exercise.py)
- [Supplied expected output](docs/expected_output.txt)
- [Automated checks](tests/test_18.py)

## Run locally

Use Python 3.10+ from this episode directory. Install CPU PyTorch via the requirements file.

```powershell
python -m pip install -r requirements.txt
python solutions/cw18_inference_optimization.py
python -m unittest discover -s tests -v
```

Complete the TODO in `weight_storage_bytes`, then run:

```powershell
python tests/student_checks.py
```

The starter intentionally raises NotImplementedError until completed. The solution is byte-for-byte from the supplied ZIP; the original source is also preserved under docs. See [verification](docs/VERIFICATION.md) for actual execution status.

## Scope

No GPU kernels, real collectives or measured production speedups.

Course code playlist: https://www.youtube.com/playlist?list=PLT_SjLfze8uY
