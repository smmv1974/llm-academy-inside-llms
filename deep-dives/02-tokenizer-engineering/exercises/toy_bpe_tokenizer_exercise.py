"""LLM ACADEMY — Deep Dive 02: Student Exercise — Build a Toy BPE Tokenizer.

Complete the four TODOs without looking at ../solutions/toy_bpe_tokenizer.py.
All functions must preserve the same signatures as the source lesson.

This is character-level educational BPE, NOT a byte-level tokenizer or
an actual model checkpoint's tokenizer. Python 3.9+; standard library only.
"""
from collections import Counter
from typing import Dict, List, Tuple


def get_stats(vocab: Dict[Tuple[str, ...], int]) -> Counter:
    """Return weighted counts for adjacent symbol pairs.

    Example: {('l','o','w'):2, ('l','o','w','e','r'):1}
    gives ('l','o'):3 and ('o','w'):3.

    TODO 1: Iterate through each word tuple and each neighboring pair.
    Add the frequency of the word to its pair count.
    """
    raise NotImplementedError("TODO 1: compute weighted adjacent-pair counts")


def merge_vocab(
    pair: Tuple[str, str], vocab: Dict[Tuple[str, ...], int]
) -> Dict[Tuple[str, ...], int]:
    """Replace a selected adjacent pair with its concatenated symbol.

    Example: ('l','o') converts ('l','o','w') to ('lo','w').

    TODO 2: For each word, scan left-to-right. On a match append the
    concatenated symbol and advance by 2; otherwise copy the symbol and
    advance by 1. Keep each word's original frequency.
    """
    raise NotImplementedError("TODO 2: merge one selected adjacent pair")


def train_toy_bpe(
    corpus_counts: Dict[str, int], num_merges: int = 2
) -> List[Tuple[str, str]]:
    """Learn merges by highest weighted frequency, alphabetical on ties.

    TODO 3: Convert words to tuples of characters, compute stats, find
    the maximum frequency, sort tied pairs lexicographically, call
    merge_vocab and store each selected pair. Stop if no pairs remain.
    Match the source solution's printed line for each merge.
    """
    raise NotImplementedError("TODO 3: train the toy BPE merges")


def tokenize_word(word: str, merges: List[Tuple[str, str]]) -> List[str]:
    """Split a new word into characters and apply trained merges in order.

    TODO 4: For each pair in merges, scan the current token list and
    merge any adjacent match. Return the final pieces.
    """
    raise NotImplementedError("TODO 4: apply merges to an unseen word")


if __name__ == "__main__":
    # Expected, AFTER solving TODOs:
    # Merge 1: ('l', 'o') (freq=3)
    # Merge 2: ('lo', 'w') (freq=3)
    # Tokenization of 'lowest': ['low', 'e', 's', 't'] (len=4)
    corpus = {"low": 2, "lower": 1}
    learned_merges = train_toy_bpe(corpus, num_merges=2)
    tokens = tokenize_word("lowest", learned_merges)
    print(f"Tokenization of 'lowest': {tokens} (len={len(tokens)})")
