# Inside the Code — Lesson 06: Position and Head Designs: RoPE, ALiBi, MHA/GQA/MQA

This folder accompanies the LLM Academy code walkthrough. It uses the **exact uploaded source**, a commented solution, a TODO-based exercise, and Python tests.

## Run the example

From this lesson folder, use:

```powershell
python -m pip install -r requirements.txt
python solutions/cw6_position_and_head_designs.py
python -m unittest discover -s tests -p 'test_06.py' -v
```

## Practice

Edit `exercises/cw6_position_and_head_designs_exercise.py`. Implement TODOs, then run:

```powershell
python -m unittest discover -s tests -p 'student_checks.py' -v
```

For the explanation and assignments, see [`docs/lesson_notes.md`](docs/lesson_notes.md). The untouched file supplied for the video is [`docs/extracted_original.py`](docs/extracted_original.py).

## YouTube

- [Inside the Code playlist](https://www.youtube.com/playlist?list=PLT_SjLfze8uY)
- **This lesson's video URL:** add the individual YouTube link after publishing

## Scope
2d rotary positions, causal alibi biases, kv-head sharing and cache arithmetic. This is a teaching demo, not a production benchmark.
