# Tokenizer Engineering — Lab Notes

## 1. Core concept

A production tokenizer may normalize and pre-tokenize text, segment it into pieces, and map those pieces to integer vocabulary IDs. Decoding uses the matching vocabulary and decoding rules. IDs are indices, not semantic vectors. BPE learns merge rules from corpus frequencies; runtime segmentation applies the learned rules without retraining.

## 2. Worked example

Corpus: `low` × 2, `lower` × 1.

| Pair | Weighted frequency |
|---|---:|
| l + o | 3 |
| o + w | 3 |
| w + e | 1 |
| e + r | 1 |

The pair count is the sum of each within-word occurrence multiplied by its word frequency. Ties are resolved lexicographically: `('l','o')` wins before `('o','w')`.

Merge 1: `l o w` → `lo w`; `l o w e r` → `lo w e r`. Recount: `lo+w=3`, `w+e=1`, `e+r=1`.

Merge 2: `lo w` → `low`; `lo w e r` → `low e r`.

Encoding an unseen word: `[l,o,w,e,s,t]` → `[lo,w,e,s,t]` → `[low,e,s,t]`.

## 3. Source walkthrough

| Function | Responsibility |
|---|---|
| `get_stats` | Count adjacent pairs using Counter; `+= freq` weights each occurrence. |
| `merge_vocab` | Scan each word, consume two symbols on a match and one otherwise. |
| `train_toy_bpe` | Recount pairs, select maximum frequency, break ties, update vocabulary and record merges. |
| `tokenize_word` | Apply ordered rules to a new word and return strings. |

The main block trains two merges and prints the segmentation. Imports and assignments do not print output by themselves.

## 4. Exercises and checkpoints

Implement each TODO in source order. Run the tests after completing all four functions. Predict the output before changing `num_merges`.

| Budget | Expected segmentation of lowest | Count |
|---:|---|---:|
| 0 | l, o, w, e, s, t | 6 |
| 1 | lo, w, e, s, t | 5 |
| 2 | low, e, s, t | 4 |
| 3 | low, e, s, t | 4 |

The third rule is `('e','r')`; it is absent in `lowest`. Try a larger corpus and explain how the tie-break changes. Test repeated symbols (`aaa`) to understand non-overlapping merges. The toy accepts unseen characters directly rather than enforcing a fixed vocabulary.

## 5. Production extension (not implemented in this lab)

Use a checkpoint's matching tokenizer to measure raw text and chat-formatted input IDs. Compare English, code and multilingual strings, inspect special tokens and verify decoding under the tokenizer's normalization rules. Record the exact checkpoint and measured counts; there is no universal language token ratio. Chat templates serialize roles and content using model-specific delimiters; they are not a security boundary. Dense attention has quadratic sequence-length scaling in standard full attention, while KV-cache storage scales linearly with cached sequence length for a fixed model. Vocabulary size also affects embedding and output-head dimensions.

## 6. Completion checklist

- Explain frequency weighting and tie-breaking.
- Demonstrate both merge steps and the four-piece result.
- Pass all automated tests against the exercise.
- Explain why toy BPE differs from a checkpoint tokenizer.
