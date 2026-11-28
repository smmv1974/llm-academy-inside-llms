"""Deep Dive 01 — a toy autoregressive next-token generator.

This is the worked Python example extracted and annotated from the course notes.
It uses an explicitly defined probability table, NOT a trained LLM.

Run:
    python solutions/autoregressive_generator.py
"""

import random
from typing import Dict, List, Tuple

# A distribution assigns a probability to each possible NEXT token.
Distribution = Dict[str, float]
# The full table maps an entire prefix/state to its next-token distribution.
TransitionTable = Dict[str, Distribution]
# Trace entry: (step number, prefix BEFORE selection, selected token, its probability).
TraceEntry = Tuple[int, str, str, float]

# Special token indicating that generation should stop.
EOS = "<EOS>"


def stable_sample(
    distribution: Distribution,
    greedy: bool = False,
    seed: int = 42,
) -> str:
    """Select one token by greedy argmax or a reproducible weighted draw.

    The probabilities are already normalized; there are no logits/softmax here.
    `random.Random(seed)` avoids changing Python's process-wide random state.
    The teaching example uses one reproducible seed for each generation step.
    """
    if not distribution:
        raise ValueError("The next-token distribution must not be empty.")

    tokens = list(distribution)          # Maintain insertion order for reproducibility.
    probabilities = list(distribution.values())

    # Do not let invalid values silently corrupt our sampling experiment.
    if any(not (0.0 <= p <= 1.0) for p in probabilities):
        raise ValueError("Each probability must be between 0 and 1.")
    if abs(sum(probabilities) - 1.0) >= 1e-5:
        raise ValueError("Next-token probabilities must sum to 1.")

    if greedy:
        # Argmax: always take the largest probability; ties use insertion order.
        return max(distribution, key=distribution.get)

    # Sample according to the provided weights (not uniformly).
    rng = random.Random(seed)
    return rng.choices(tokens, weights=probabilities, k=1)[0]


def run_autoregressive_generator(
    initial_prefix: str,
    transition_table: TransitionTable,
    max_tokens: int = 5,
    greedy: bool = False,
    base_seed: int = 100,
) -> List[TraceEntry]:
    """Generate tokens one at a time, updating the prefix after each selection.

    1. Find P(next token | current prefix) from the toy lookup table.
    2. Choose one token using greedy or stochastic sampling.
    3. Record the decision (including its conditional probability).
    4. Stop if it is EOS, otherwise append it to the prefix and repeat.

    Missing prefixes lead to an EOS-only distribution, mirroring the source.
    This is a designed safety fallback, NOT how a real LLM finds probabilities.
    """
    if max_tokens < 0:
        raise ValueError("max_tokens cannot be negative.")

    current_prefix = initial_prefix
    trace: List[TraceEntry] = []

    for step in range(1, max_tokens + 1):
        # Read the conditional distribution for exactly the current prefix.
        distribution = transition_table.get(current_prefix, {EOS: 1.0})

        # The seed changes each step but stays repeatable across complete runs.
        chosen_token = stable_sample(
            distribution, greedy=greedy, seed=base_seed + step
        )
        token_probability = distribution[chosen_token]
        trace.append((step, current_prefix, chosen_token, token_probability))

        if chosen_token == EOS:
            break  # The stop token is recorded, but never appended to the prefix.

        # In this toy, underscores are just a readable way to encode full prefixes.
        current_prefix = (
            f"{current_prefix}_{chosen_token}" if current_prefix else chosen_token
        )

    return trace  # Could stop because of EOS OR because max_tokens was reached.


# These illustrative, manually specified probabilities are not from a model.
TOY_TRANSITIONS: TransitionTable = {
    "START": {"Inside": 0.70, "Beyond": 0.20, "Under": 0.10},
    "START_Inside": {"the": 0.80, "an": 0.15, "all": 0.05},
    "START_Inside_the": {"Model": 0.60, "Transformer": 0.30, EOS: 0.10},
    "START_Inside_the_Model": {EOS: 1.00},
}


def print_trace(label: str, trace: List[TraceEntry]) -> None:
    """Display decisions AND a cumulative probability for the generated path."""
    print(f"\n--- {label} ---")
    path_probability = 1.0
    for step, prefix, token, probability in trace:
        path_probability *= probability  # Product of conditional probabilities.
        print(
            f"Step {step} | Prefix: '{prefix}' -> "
            f"Emitted: '{token}' (p={probability:.2f})"
        )
    print(f"Generated path likelihood (including EOS if present): {path_probability:.3f}")


if __name__ == "__main__":
    # Greedy: reproducibly chooses the highest-probability candidate at each step.
    greedy_trace = run_autoregressive_generator(
        "START", TOY_TRANSITIONS, greedy=True
    )
    print_trace("Greedy run", greedy_trace)

    # Stochastic: reproducible weighted draws can choose a different branch.
    stochastic_trace = run_autoregressive_generator(
        "START", TOY_TRANSITIONS, greedy=False, base_seed=101
    )
    print_trace("Stochastic run (base_seed=101)", stochastic_trace)
