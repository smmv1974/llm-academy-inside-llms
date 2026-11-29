# Deep Dive 02 — Build a Tokenizer Lab: BPE, Special Tokens and Context Cost

**Course:** LLM Academy — Inside LLMs  
**Code walkthrough:** Companion to Masterclass 02 (YouTube link: add after publication)  
**Prerequisite theory:** [Masterclass 01 on YouTube](https://youtu.be/vCJgrX0-vyg)  
**Playlist:** [Complete masterclass](https://www.youtube.com/playlist?list=PLFWwy9xrhjUg) *(verify the playlist ID before publishing)*  
**Python:** 3.9+; **dependencies:** standard library only.

## What is actually implemented?

The provided lesson source contains a **toy character-based BPE learner and word segmenter**, using the built-in `collections.Counter`. We have extracted that Python code and added explanatory comments; the core algorithm and demonstration are preserved.

It demonstrates four distinct functions:

1. `get_stats` — count adjacent symbol pairs weighted by word frequency.
2. `merge_vocab` — merge a selected neighboring pair across the corpus.
3. `train_toy_bpe` — learn the highest-frequency merge, breaking ties alphabetically.
4. `tokenize_word` — apply learned merges to an unseen word.

**Scope boundary:** Although the masterclass also covers real checkpoint tokenizers, token IDs, Unicode normalization, and chat templates, **the Python code block in the uploaded lesson does not implement those features**. This reference program is **not** a byte-level BPE implementation, Hugging Face tokenizer, or production tokenizer. No real checkpoint is downloaded or benchmarked.

## Code and learning materials

| File | Purpose |
|---|---|
| `solutions/toy_bpe_tokenizer.py` | Extracted Python source, with instructional comments and executable demonstration. |
| `exercises/toy_bpe_tokenizer_exercise.py` | Student version with four clearly defined TODO exercises. |
| `tests/test_tokenizer.py` | Automated checks for the completed solution or student exercise. |
| `docs/lesson_notes.md` | Worked pair counts, architecture, practice tasks and limitations. |

## Run the code

From `deep-dives/02-tokenizer-engineering/`:

```bash
python solutions/toy_bpe_tokenizer.py
python -m unittest discover -s tests -v
```

Expected reference output:

```text
Merge 1: ('l', 'o') (freq=3)
Merge 2: ('lo', 'w') (freq=3)
Tokenization of 'lowest': ['low', 'e', 's', 't'] (len=4)
```

## Complete the student exercise

```bash
python exercises/toy_bpe_tokenizer_exercise.py
```

The starter intentionally raises `NotImplementedError` until the four TODOs are completed. Once done, test your own implementation:

**Windows PowerShell**

```powershell
$env:TEST_TARGET = 'exercise'
python -m unittest discover -s tests -v
Remove-Item Env:TEST_TARGET
```

**Linux/macOS**

```bash
TEST_TARGET=exercise python -m unittest discover -s tests -v
```

## YouTube + GitHub workflow

Use `solutions/toy_bpe_tokenizer.py` as the code displayed on the **left side** of your walkthrough. On the **right side**, show weighted pair counts, the two merge operations and `[low, e, s, t]` as the final result. Point learners to `exercises/` first, then `solutions/` for comparison. Add the published code-walkthrough YouTube URL above after it is live.

## Important technical caveats

- The corpus and tie-breaking rule are illustrative; real BPE preprocessing and merges depend on a chosen checkpoint.
- This program does not assign vocabulary integer IDs or serialize chat role markers; those are described in the lesson, not present in its code sample.
- The two trained merges were learned from `low` and `lower`; the other characters in `lowest` are assumed available in the base character alphabet.
- Real token counts and pricing must be measured with the target tokenizer. There is no universal words-to-tokens ratio.
