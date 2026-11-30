"""
LLM ACADEMY — Inside LLMs: Deep Dive 02
Byte-Pair Encoding (BPE) Learner and Subword Tokenizer
"""
from collections import Counter
from typing import Dict, List, Tuple

def get_stats(vocab: Dict[Tuple[str, ...], int]) -> Counter:
    """Count frequency of adjacent symbol pairs across the corpus vocabulary."""
    # TODO: Iterate over each word tuple and each adjacent pair; add freq to a Counter.
    raise NotImplementedError("Implement get_stats")

def merge_vocab(pair: Tuple[str, str], vocab: Dict[Tuple[str, ...], int]) -> Dict[Tuple[str, ...], int]:
    """Apply the selected symbol merge across all words in the vocabulary."""
    # TODO: Scan each word left to right. On a match append the joined pair and advance by two; otherwise copy one symbol. Preserve frequency.
    raise NotImplementedError("Implement merge_vocab")

def train_toy_bpe(corpus_counts: Dict[str, int], num_merges: int = 2) -> List[Tuple[str, str]]:
    """Trains BPE merges with deterministic alphabetical tie-breaking."""
    # TODO: Convert words to character tuples, count pairs, stop if none remain, choose the lexicographically first maximum-frequency pair, merge and record it. Print each merge.
    raise NotImplementedError("Implement train_toy_bpe")

def tokenize_word(word: str, merges: List[Tuple[str, str]]) -> List[str]:
    """Segments a word into subwords using learned merges."""
    # TODO: Start with list(word), apply each learned pair in order using a left-to-right scan, and return the resulting list.
    raise NotImplementedError("Implement tokenize_word")

if __name__ == "__main__":
    corpus = {"low": 2, "lower": 1}
    learned_merges = train_toy_bpe(corpus, num_merges=2)
    tokens = tokenize_word("lowest", learned_merges)
    print(f"Tokenization of 'lowest': {tokens} (len={len(tokens)})")
