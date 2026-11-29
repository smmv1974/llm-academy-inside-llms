"""
LLM ACADEMY — Inside LLMs: Deep Dive 02
Byte-Pair Encoding (BPE) Learner and Subword Tokenizer
"""
# The reference program uses the Python standard library only.
# BPE here begins from character symbols within each whole word.
# A Counter accumulates weighted adjacent-pair frequencies.
from collections import Counter
from typing import Dict, List, Tuple

def get_stats(vocab: Dict[Tuple[str, ...], int]) -> Counter:
    """Count frequency of adjacent symbol pairs across the corpus vocabulary."""
    pairs = Counter()
    # Example: ("l", "o") occurs in "low" twice and "lower" once,
    # so the weighted count is 2 + 1 = 3.
    for word_tuple, freq in vocab.items():
        # The final symbol has no symbol immediately to its right.
        for i in range(len(word_tuple) - 1):
            pair = (word_tuple[i], word_tuple[i + 1])
            pairs[pair] += freq
    return pairs

def merge_vocab(pair: Tuple[str, str], vocab: Dict[Tuple[str, ...], int]) -> Dict[Tuple[str, ...], int]:
    """Apply the selected symbol merge across all words in the vocabulary."""
    new_vocab = {}
    # The winning adjacent pair becomes a single new symbol, e.g. l + o -> lo.
    bigram = pair
    replacement = "".join(pair)
    
    for word_tuple, freq in vocab.items():
        new_word = []
        i = 0
        # Scan from left to right. A matching pair consumes two old symbols.
        # Otherwise keep one symbol and advance by one.
        while i < len(word_tuple):
            if i < len(word_tuple) - 1 and (word_tuple[i], word_tuple[i + 1]) == bigram:
                new_word.append(replacement)
                i += 2
            else:
                new_word.append(word_tuple[i])
                i += 1
        new_vocab[tuple(new_word)] = freq
    return new_vocab

def train_toy_bpe(corpus_counts: Dict[str, int], num_merges: int = 2) -> List[Tuple[str, str]]:
    """Trains BPE merges with deterministic alphabetical tie-breaking."""
    # Start with a character-level representation of every training word.
    # The corpus_counts value is its frequency (not a token ID).
    vocab = {tuple(list(w)): freq for w, freq in corpus_counts.items()}
    merges = []
    
    for step in range(num_merges):
        # Recount pairs after every merge: the symbol sequence changes.
        stats = get_stats(vocab)
        if not stats:
            break
        max_freq = max(stats.values())
        candidates = [pair for pair, freq in stats.items() if freq == max_freq]
        # Resolve frequency ties alphabetically for a reproducible demo.
        # For the source corpus, (l,o) and (o,w) tie at frequency 3.
        best_pair = sorted(candidates, key=lambda p: (p[0], p[1]))[0]
        
        vocab = merge_vocab(best_pair, vocab)
        merges.append(best_pair)
        print(f"Merge {step + 1}: {best_pair} (freq={max_freq})")
        
    return merges

def tokenize_word(word: str, merges: List[Tuple[str, str]]) -> List[str]:
    """Segments a word into subwords using learned merges."""
    # Encoding begins at characters; apply the LEARNED merges in rank/order.
    # This is not a Hugging Face tokenizer and has no special-token handling.
    word_tokens = list(word)
    for pair in merges:
        replacement = "".join(pair)
        new_tokens = []
        i = 0
        while i < len(word_tokens):
            if i < len(word_tokens) - 1 and (word_tokens[i], word_tokens[i + 1]) == pair:
                new_tokens.append(replacement)
                i += 2
            else:
                new_tokens.append(word_tokens[i])
                i += 1
        word_tokens = new_tokens
    return word_tokens

if __name__ == "__main__":
    # These are synthetic word-frequency counts used in the source lesson.
    corpus = {"low": 2, "lower": 1}
    learned_merges = train_toy_bpe(corpus, num_merges=2)
    # "lowest" is not in the training corpus. Only two merges are learned.
    # Expected result: ['low', 'e', 's', 't'] (four tokens).
    tokens = tokenize_word("lowest", learned_merges)
    print(f"Tokenization of 'lowest': {tokens} (len={len(tokens)})")
