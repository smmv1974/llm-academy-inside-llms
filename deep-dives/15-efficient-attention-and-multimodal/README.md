# Deep Dive 15 — Efficient Attention & Multimodal

**LLM Academy | Inside the Code | CW-15**

Build full and sliding-window causal masks; project visual features into model dimension; concatenate vision and text; compare SDPA with a dense reference.

## Start here

- [Lesson notes](docs/lesson_notes.md)
- [Original walkthrough and reference solution](solutions/cw15_efficient_attention_and_multimodal.py)
- [Student exercise](exercises/cw15_efficient_attention_and_multimodal_exercise.py)
- [Supplied expected output](docs/expected_output.txt)
- [Automated checks](tests/test_15.py)

## Run locally

Use Python 3.10+ from this episode directory. Install CPU PyTorch via the requirements file.

```powershell
python -m pip install -r requirements.txt
python solutions/cw15_efficient_attention_and_multimodal.py
python -m unittest discover -s tests -v
```

Complete the TODO in `build_attention_masks`, then run:

```powershell
python tests/student_checks.py
```

The starter intentionally raises NotImplementedError until completed. The solution is byte-for-byte from the supplied ZIP; the original source is also preserved under docs. See [verification](docs/VERIFICATION.md) for actual execution status.

## Scope

A dense masked matrix is still dense; CPU SDPA does not prove CUDA FlashAttention execution.

Course code playlist: https://www.youtube.com/playlist?list=PLT_SjLfze8uY
