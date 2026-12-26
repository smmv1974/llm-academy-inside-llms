# Deep Dive 19 — Context & Prompt Assembly

**LLM Academy | Inside the Code | CW-19**

Build a priority-aware context packer; reserve output tokens; preserve mandatory blocks; drop optional evidence that cannot fit.

## Start here

- [Lesson notes](docs/lesson_notes.md)
- [Original walkthrough and reference solution](solutions/cw19_context_and_prompt_assembly.py)
- [Student exercise](exercises/cw19_context_and_prompt_assembly_exercise.py)
- [Supplied expected output](docs/expected_output.txt)
- [Automated checks](tests/test_19.py)

## Run locally

Use Python 3.10+ from this episode directory. No third-party package is required.

```powershell
python -m pip install -r requirements.txt
python solutions/cw19_context_and_prompt_assembly.py
python -m unittest discover -s tests -v
```

Complete the TODO in `PriorityContextPacker.pack`, then run:

```powershell
python tests/student_checks.py
```

The starter intentionally raises NotImplementedError until completed. The solution is byte-for-byte from the supplied ZIP; the original source is also preserved under docs. See [verification](docs/VERIFICATION.md) for actual execution status.

## Scope

Explicit example counts and a whitespace mock tokenizer; not a production tokenizer or security boundary.

Course code playlist: https://www.youtube.com/playlist?list=PLT_SjLfze8uY
