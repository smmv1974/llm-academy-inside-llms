# Deep Dive 16 — Inference & KV Cache

**LLM Academy | Inside the Code | CW-16**

Trace causal prefill and incremental decoding with RoPE; compare cached and uncached outputs; audit GQA/MHA/MQA cache sizes and score counts.

## Start here

- [Lesson notes](docs/lesson_notes.md)
- [Original walkthrough and reference solution](solutions/cw16_inference_and_kv_cache.py)
- [Student exercise](exercises/cw16_inference_and_kv_cache_exercise.py)
- [Supplied expected output](docs/expected_output.txt)
- [Automated checks](tests/test_16.py)

## Run locally

Use Python 3.10+ from this episode directory. Install CPU PyTorch via the requirements file.

```powershell
python -m pip install -r requirements.txt
python solutions/cw16_inference_and_kv_cache.py
python -m unittest discover -s tests -v
```

Complete the TODO in `kv_cache_bytes`, then run:

```powershell
python tests/student_checks.py
```

The starter intentionally raises NotImplementedError until completed. The solution is byte-for-byte from the supplied ZIP; the original source is also preserved under docs. See [verification](docs/VERIFICATION.md) for actual execution status.

## Scope

One-layer CPU model with theoretical payload accounting, not a latency or serving benchmark.

Course code playlist: https://www.youtube.com/playlist?list=PLT_SjLfze8uY
