"""Deep Dive 01 student exercise: build an autoregressive generator.

Complete the TODO functions. No third-party packages are required.
Run tests against your work using:
    python -m unittest discover -s tests -v
(From inside this topic folder, with TEST_TARGET=exercise environment variable.)
"""

import random
from typing import Dict, List, Tuple

Distribution = Dict[str, float]
TransitionTable = Dict[str, Distribution]
TraceEntry = Tuple[int, str, str, float]
EOS = "<EOS>"

# The same probability table is used in the video and completed solution.
TOY_TRANSITIONS: TransitionTable = {
    "START": {"Inside": 0.70, "Beyond": 0.20, "Under": 0.10},
    "START_Inside": {"the": 0.80, "an": 0.15, "all": 0.05},
    "START_Inside_the": {"Model": 0.60, "Transformer": 0.30, EOS: 0.10},
    "START_Inside_the_Model": {EOS: 1.00},
}


def stable_sample(
    distribution: Distribution,
    greedy: bool = False,
    seed: int = 42,
) -> str:
    """Return a greedy or seeded random next token.

    TODO 1: Reject empty distributions, invalid probabilities, and sums != 1.
    TODO 2: For greedy, return the highest-probability token.
    TODO 3: Otherwise sample with random.Random(seed).choices(...).
    Hint: Use list(distribution) and list(distribution.values()).
    """
    raise NotImplementedError("TODO: implement stable_sample")


def run_autoregressive_generator(
    initial_prefix: str,
    transition_table: TransitionTable,
    max_tokens: int = 5,
    greedy: bool = False,
    base_seed: int = 100,
) -> List[TraceEntry]:
    """Return a list of (step, prefix, token, conditional_probability).

    TODO 4: Reject a negative max_tokens.
    TODO 5: For each step from 1 through max_tokens, find the current
            prefix's distribution; if missing, fall back to {EOS: 1.0}.
    TODO 6: Call stable_sample(distribution, greedy, base_seed + step).
    TODO 7: Record the chosen token and its probability.
    TODO 8: If token == EOS, stop; else append '_<token>' to the prefix.
    TODO 9: Return the full trace. Zero max_tokens returns an empty trace.
    """
    raise NotImplementedError("TODO: implement run_autoregressive_generator")


def print_trace(label: str, trace: List[TraceEntry]) -> None:
    """BONUS: Print each step and the product of conditional probabilities."""
    raise NotImplementedError("BONUS: implement print_trace")


if __name__ == "__main__":
    trace = run_autoregressive_generator("START", TOY_TRANSITIONS, greedy=True)
    print_trace("Greedy run", trace)
