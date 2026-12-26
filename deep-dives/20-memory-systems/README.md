# Deep Dive 20 — LLM Memory Systems

**LLM Academy | Inside the Code | CW-20**

Build scoped SQLite preference storage; test 30-day TTL, preference corrections, versioning, deletion and optional persistence and consent audits.

## Start here

- [Lesson notes](docs/lesson_notes.md)
- [Original walkthrough and reference solution](solutions/cw20_memory_systems.py)
- [Student exercise](exercises/cw20_memory_systems_exercise.py)
- [Supplied expected output](docs/expected_output.txt)
- [Automated checks](tests/test_20.py)

## Run locally

Use Python 3.10+ from this episode directory. No third-party package is required.

```powershell
python -m pip install -r requirements.txt
python solutions/cw20_memory_systems.py
python -m unittest discover -s tests -v
```

Complete the TODO in `ScopedMemoryManager.get_active_preferences`, then run:

```powershell
python tests/student_checks.py
```

The starter intentionally raises NotImplementedError until completed. The solution is byte-for-byte from the supplied ZIP; the original source is also preserved under docs. See [verification](docs/VERIFICATION.md) for actual execution status.

## Scope

Application-level memory toy; not production consent management, thread safety or proof of regulatory compliance.

Course code playlist: https://www.youtube.com/playlist?list=PLT_SjLfze8uY
