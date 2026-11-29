# Deep Dive 02 — BPE Tokenizer Engineering: Supporting Notes

## 1. Learning outcome

Implement a minimal frequency-based **Byte-Pair Encoding-style** subword merge learner in Python and explain how a previously unseen word is segmented by applying learned merges. This sample is **character-level educational BPE**, not an actual byte-level or pretrained tokenizer.

The masterclass additionally discusses real tokenizers, special tokens, templates and context cost. The uploaded code demonstrates only the BPE learner and segmenter.

## 2. Source example: training corpus

| Training word | Frequency | Initial symbols |
|---|---:|---|
| `low` | 2 | `[l, o, w]` |
| `lower` | 1 | `[l, o, w, e, r]` |

Weighted adjacent-pair count:

\[F(a,b)=\sum_{w\in C} f(w)\,\operatorname{count}((a,b)\text{ in }w)\]

| Pair | Frequency |
|---|---:|
| `(l, o)` | 3 |
| `(o, w)` | 3 |
| `(w, e)` | 1 |
| `(e, r)` | 1 |

The source code selects the **alphabetically first** pair when there is a tie. In this corpus, `(l, o)` beats `(o, w)`.

### Merge 1

```text
(l, o) → lo
low    : [l, o, w]        → [lo, w]         frequency 2
lower  : [l, o, w, e, r]  → [lo, w, e, r]   frequency 1
```

Recount the updated pairs: `(lo, w)` now appears **3 times**.

### Merge 2

```text
(lo, w) → low
low    : [lo, w]        → [low]         frequency 2
lower  : [lo, w, e, r]  → [low, e, r]   frequency 1
```

The learned merge list is `[('l', 'o'), ('lo', 'w')]`.

### Tokenize an unseen word

The input `lowest` is initialized as six characters `[l,o,w,e,s,t]`.

```text
[l, o, w, e, s, t]
      ↓ merge 1 (l+o)
[lo, w, e, s, t]
      ↓ merge 2 (lo+w)
[low, e, s, t]
```

**Final count: 4 toy subword tokens.** The base alphabet must contain `s` and `t` for this example.

## 3. Relating code to concepts

| Function | Input | Transformation | Output |
|---|---|---|---|
| `get_stats` | Word symbol tuples and frequencies | Weighted counts of neighboring pairs | `Counter` of pair frequencies |
| `merge_vocab` | Selected pair and corpus | Replace pair with one combined symbol | New weighted symbol corpus |
| `train_toy_bpe` | Word-frequency mapping | Repeat counting, tie-break, merging | Ordered list of learned merges |
| `tokenize_word` | Unseen string and merges | Apply merges in learned order | List of subword pieces |

**Why the order matters:** BPE merge order records which combined symbols are available at each stage. Applying the selected merges to a word can produce fewer symbols than character-only segmentation.

## 4. Exercises

1. Fill TODOs 1–4 in `exercises/toy_bpe_tokenizer_exercise.py`.
2. Compute the initial weighted pair frequencies on paper before running code.
3. Explain why the tie-breaking rule selects `(l,o)` first.
4. Run the solution and reproduce `[low,e,s,t]` for `lowest`.
5. Experiment with `num_merges=0` and `num_merges=1` and explain how the result changes.
6. Modify a **copy** of the training corpus, rerun the learner and examine the changed merges.

## 5. Conceptual next experiment (not provided in the extracted Python)

For a particular compatible pretrained tokenizer, a separate future lab could:

- load and identify the exact tokenizer checkpoint;
- inspect actual `encode` and `decode` results and special token IDs;
- compare raw text and `apply_chat_template` serialization;
- count tokens for English, code and non-English strings;
- test round-trip behavior; and
- measure overhead before making context-cost conclusions.

Do **not** report those as results of this toy script.

## 6. Engineering limits and misconceptions

- Subword **pieces are not necessarily words**. A subword can be a small piece, or sometimes a whole word.
- The code does not map symbols to numeric IDs; that stage exists in a full tokenizer.
- This code uses Python characters, not byte-level merges. Real tokenizer pipelines may include byte fallback, normalization and pre-tokenization.
- Chat-template control tokens, their placement, and cost are checkpoint-dependent. Model templates must be inspected, not guessed.
- Sequence-length changes can affect memory and compute, but an end-to-end speedup or multilingual ratio requires measurements using a specified model and workload.

## 7. GitHub & video

Theory: https://www.youtube.com/playlist?list=PLFWwy9xrhjUg  
Lesson 02 source folder (after upload): https://github.com/smmv1974/llm-academy-inside-llms/tree/main/deep-dives/02-tokenizer-engineering
