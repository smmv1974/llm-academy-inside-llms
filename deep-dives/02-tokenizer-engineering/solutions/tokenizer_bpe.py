"""
LLM ACADEMY — Inside LLMs: Deep Dive 02
Byte-Pair Encoding (BPE) Learner and Subword Tokenizer
"""
from collections import Counter
from typing import Dict, List, Tuple

def get_stats(vocab: Dict[Tuple[str, ...], int]) -> Counter:
    """Count frequency of adjacent symbol pairs across the corpus vocabulary."""
    # Count every occurrence, weighted by the word frequency.
    pairs = Counter()
    for word_tuple, freq in vocab.items():
        for i in range(len(word_tuple) - 1):
            pair = (word_tuple[i], word_tuple[i + 1])
            pairs[pair] += freq
    return pairs

def merge_vocab(pair: Tuple[str, str], vocab: Dict[Tuple[str, ...], int]) -> Dict[Tuple[str, ...], int]:
    """Apply the selected symbol merge across all words in the vocabulary."""
    new_vocab = {}
    bigram = pair
    # Combine the selected symbols into a single subword.
    replacement = "".join(pair)
    
    for word_tuple, freq in vocab.items():
        new_word = []
        i = 0
        while i < len(word_tuple):
            if i < len(word_tuple) - 1 and (word_tuple[i], word_tuple[i + 1]) == bigram:
                new_word.append(replacement)
                i += 2  # Consume both matching symbols.
            else:
                new_word.append(word_tuple[i])
                i += 1
        new_vocab[tuple(new_word)] = freq
    return new_vocab

def train_toy_bpe(corpus_counts: Dict[str, int], num_merges: int = 2) -> List[Tuple[str, str]]:
    """Trains BPE merges with deterministic alphabetical tie-breaking."""
    vocab = {tuple(list(w)): freq for w, freq in corpus_counts.items()}
    merges = []
    
    for step in range(num_merges):
        stats = get_stats(vocab)
        if not stats:
            break
        # Recompute counts after each merge; resolve ties lexicographically.
        max_freq = max(stats.values())
        candidates = [pair for pair, freq in stats.items() if freq == max_freq]
        best_pair = sorted(candidates, key=lambda p: (p[0], p[1]))[0]
        
        vocab = merge_vocab(best_pair, vocab)
        merges.append(best_pair)
        print(f"Merge {step + 1}: {best_pair} (freq={max_freq})")
        
    return merges

def tokenize_word(word: str, merges: List[Tuple[str, str]]) -> List[str]:
    """Segments a word into subwords using learned merges."""
    # Apply learned rules in order, without retraining.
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
    corpus = {"low": 2, "lower": 1}
    learned_merges = train_toy_bpe(corpus, num_merges=2)
    tokens = tokenize_word("lowest", learned_merges)
    print(f"Tokenization of 'lowest': {tokens} (len={len(tokens)})")
