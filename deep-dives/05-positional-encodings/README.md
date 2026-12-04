# Inside the Code — Lesson 05: Positional Encodings: RoPE, ALiBi and GQA

This folder accompanies the LLM Academy code walkthrough. It uses the **exact uploaded source**, a commented solution, a TODO-based exercise, and Python tests.

## Run the example

From this lesson folder, use:

```powershell
python -m pip install -r requirements.txt
python solutions/cw5_positional_encodings_walkthrough.py
python -m unittest discover -s tests -p 'test_05.py' -v
```

## Practice

Edit `exercises/cw5_positional_encodings_walkthrough_exercise.py`. Implement TODOs, then run:

```powershell
python -m unittest discover -s tests -p 'student_checks.py' -v
```

For the explanation and assignments, see [`docs/lesson_notes.md`](docs/lesson_notes.md). The untouched file supplied for the video is [`docs/extracted_original.py`](docs/extracted_original.py).

## YouTube

- [Inside the Code playlist](https://www.youtube.com/playlist?list=PLT_SjLfze8uY)
- **This lesson's video URL:** add the individual YouTube link after publishing

## Scope
Seven runnable experiments on permutation, absolute positions, rope, alibi, grouped-query attention and cache sizing. This is a teaching demo, not a production benchmark.
