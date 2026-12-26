# Deep Dive 17 — Serving & Scheduling

**LLM Academy | Inside the Code | CW-17**

Implement block allocation and reference counts; compare static and continuous batching on the same synthetic workload; inspect TTFT, TPOT and scoped prefix reuse.

## Start here

- [Lesson notes](docs/lesson_notes.md)
- [Original walkthrough and reference solution](solutions/cw17_serving_and_scheduling.py)
- [Student exercise](exercises/cw17_serving_and_scheduling_exercise.py)
- [Supplied expected output](docs/expected_output.txt)
- [Automated checks](tests/test_17.py)

## Run locally

Use Python 3.10+ from this episode directory. No third-party package is required.

```powershell
python -m pip install -r requirements.txt
python solutions/cw17_serving_and_scheduling.py
python -m unittest discover -s tests -v
```

Complete the TODO in `calculate_paged_memory`, then run:

```powershell
python tests/student_checks.py
```

The starter intentionally raises NotImplementedError until completed. The solution is byte-for-byte from the supplied ZIP; the original source is also preserved under docs. See [verification](docs/VERIFICATION.md) for actual execution status.

## Scope

Synthetic iteration steps, not real milliseconds or a vLLM performance benchmark.

Course code playlist: https://www.youtube.com/playlist?list=PLT_SjLfze8uY
