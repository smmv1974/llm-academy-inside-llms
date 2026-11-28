# Deep Dive 01 — Lesson Notes and Exercises

## The engineering problem

A large language model can produce a long, coherent answer, but causal generation works step by step: given the existing context, a model assigns scores to possible next tokens, selects one, adds it to the context, and repeats until a stopping rule is met.

The attached video source introduces the wider neural architecture (tokenizer → embedding lookup → transformer decoder → vocabulary projection → decoding). **This particular Python lab isolates the final selection-and-feedback loop**. Rather than computing probabilities with a neural network, the lab looks them up from a predefined dictionary.

## Mental model

```text
                         PREDEFINED TOY TABLE
                                |
                                v
START prefix ──> next-token distribution ──> token selector
     ^                                      |
     |                                      v
     +──────── append if not EOS ───── selected token
                                            |
                                         if EOS
                                            v
                                           STOP
```

The tutorial uses a dictionary such as:

```python
"START": {"Inside": 0.70, "Beyond": 0.20, "Under": 0.10}
```

The keys are possible next tokens and values are the probabilities for *this specific prefix*. The numbers sum to one. Once a token is selected, the prefix changes and a different distribution can apply.

### Greedy versus sampling

- **Greedy:** select the most probable next token at every step (`max`). Given the fixed table it is deterministic.
- **Seeded stochastic:** use a weighted draw. A fixed seed makes this program's example reproducible; unlike greedy, a lower-probability token may be selected.
- **Termination:** `<EOS>` explicitly stops generation. The separate `max_tokens` budget also prevents unbounded loops.
- **Unknown-prefix fallback:** in this *toy implementation*, a missing key returns `{ "<EOS>": 1.0 }`. This is a pedagogical convention, not a neural-model behavior.

## Mathematical examples

For any fixed prefix S and two continuation tokens A then B:

\[
P(A,B \mid S) = P(A \mid S) P(B \mid S,A).
\]

The **separate mathematical example from the video notes** uses `P(A|S)=0.60` and `P(B|S,A)=0.50`:

```text
0.60 × 0.50 = 0.30
```

The **runnable source-code table** instead produces this greedy trace:

| Step | Prefix before selection | Selected token | Conditional probability |
| --- | --- | --- | ---: |
| 1 | START | Inside | 0.70 |
| 2 | START_Inside | the | 0.80 |
| 3 | START_Inside_the | Model | 0.60 |
| 4 | START_Inside_the_Model | `<EOS>` | 1.00 |

Its full-path likelihood is `0.70 × 0.80 × 0.60 × 1.00 = 0.336`. Do not confuse the table-driven path (`0.336`) with the separate two-token worked example (`0.30`). These are both conditional likelihoods under illustrative distributions—not probabilities that a sentence is true.

For the actual seeded example in the included solution (`base_seed=101`), the trace is `Inside → all → <EOS>`; the final EOS comes from the explicit missing-prefix fallback.

## Exercise checklist

Work in `exercises/autoregressive_generator_exercise.py`.

- [ ] Implement `stable_sample` to reject invalid distributions.
- [ ] Add greedy (argmax) selection and seeded weighted sampling.
- [ ] Implement the step loop starting from `initial_prefix`.
- [ ] Use the supplied table, falling back to EOS for unknown states.
- [ ] Track `(step, prefix, chosen_token, probability)` in order.
- [ ] Append each non-EOS token; stop on EOS or at the token budget.
- [ ] Run the tests on your exercise code and compare to the solution.
- [ ] Bonus: implement `print_trace` with the product of chosen probabilities.

### Reflection questions

1. Why do subsequent token probabilities depend on the entire current prefix?
2. Why can greedy and stochastic decoding return different continuations from the same model distribution?
3. What happens if `max_tokens=2` and EOS has not yet been selected?
4. What is the difference between path likelihood and factual correctness?
5. Which portion of this program would need to be replaced to use a real trained model?

### Optional extension

Add an experiment that runs ten different seeds and records the selected paths. Then add a new prefix (for example, `START_Inside_all`) with a real toy continuation instead of the EOS fallback. Compare how the extra transition changes the output. Label results as *toy-table simulation*.

## Engineering limitations

This example does not teach tokenizer internals, embedding dimensions, transformer attention, gradient-based training, or production model serving. Real systems obtain logits from neural network forward passes, often use caching, may implement advanced sampling, and apply model-specific stop criteria. The source video covers these components conceptually; the Python lab is intentionally small and dependency-free.

## Suggested YouTube link text

**Code + exercise + solution:** [LLM Academy GitHub — Deep Dive 01](REPLACE_WITH_YOUR_GITHUB_REPO_URL/tree/main/deep-dives/01-llm-first-principles)

Replace that URL after you publish the repository. Avoid linking to an invented repository or suggesting that the code was pushed automatically.
