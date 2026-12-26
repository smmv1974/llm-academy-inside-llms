# LLM ACADEMY — INSIDE THE CODE | CW-17
## Building an LLM Inference Server in Python

This is the executable companion to Deep Dive 17, Serving and Scheduling. The Python code below extends the original Section 11 scaffold. It is the authoritative source for the video; use the original topic specification only for conceptual context.

## Model assumptions and boundaries
- Standard-library Python only. No trained model, GPU, actual KV tensor storage, attention kernel, wall-clock performance measurement or production server.
- Iteration-level simulator: each active request gets one unit of work per tick. Synthetic prefill chunks of up to 16 tokens; final chunk emits first token; later iterations emit one token. Real chunked prefill has scheduler-wide budgets and resource contention, not modeled here.
- Physical blocks allocated on demand. Admission reserves a conservative maximum block count logically using known output lengths, so no preemption is needed in this experiment. Static batches start when the previous cohort drains; continuous batches refill each iteration. FIFO head-of-line blocking is possible.
- Prompt plus emitted tokens counts sequence length; cached KV count excludes the newest emitted token until fed back.
- Prefix demo is separate: exact complete 64-token prefix, same model/tenant, cache-pinned shared block references; no real KV data, radix tree, eviction or partial matching. Cold baseline: 320 passes, 64 computed, 256 avoided.
- p50 and p95 use nearest-rank; single-token responses excluded from TPOT. Makespan includes arrival time from tick zero; occupancy sampled before release; idle slots counted only in active iterations. TPOT fixed at one step by design.
- The original Section 13's 185/112 figures and latency reductions are illustrative, not verified; use actual output below. A 39.5% time reduction would not mean a 39.5% throughput increase. All synthetic timings are steps, except the canonical arithmetic example using supplied millisecond timestamps.

## Complete Python source (in screen-scroll order)

```python
"""LLM ACADEMY — INSIDE THE CODE | CW-17
A CPU-only, synthetic iteration-level LLM serving simulator.
No model, GPU, tensor values, real attention kernel or measured latency.
"""
import math
import random
from collections import deque
from dataclasses import dataclass, field
from statistics import mean


class PhysicalBlockAllocator:
    def __init__(self, total_blocks, block_size=4):
        self.total_blocks = total_blocks
        self.block_size = block_size
        self.free_blocks = deque(range(total_blocks))
        self.refs = {}  # physical block ID -> reference count

    def allocate(self):
        if not self.free_blocks:
            raise MemoryError("Out of physical KV blocks")
        block_id = self.free_blocks.popleft()
        self.refs[block_id] = 1
        return block_id

    def retain(self, block_id):
        self.refs[block_id] += 1

    def free(self, block_id):
        self.refs[block_id] -= 1
        if self.refs[block_id] == 0:
            del self.refs[block_id]
            self.free_blocks.append(block_id)

    def grow(self, table, token_count):
        needed = math.ceil(token_count / self.block_size)
        while len(table) < needed:
            table.append(self.allocate())


def calculate_paged_memory(token_lengths, block_size=4):
    blocks = sum(math.ceil(n / block_size) for n in token_lengths)
    slots = blocks * block_size
    tokens = sum(token_lengths)
    return blocks, slots, tokens, slots - tokens


@dataclass
class Request:
    req_id: int
    arrival_time: int
    prompt_len: int
    output_len: int
    tokens_generated: int = 0
    admitted: int = -1
    first_token_time: int = -1
    finish_time: int = -1
    block_table: list = field(default_factory=list)
    prefill_left: int = 0

    @property
    def total_tokens(self):
        return self.prompt_len + self.tokens_generated

    def max_blocks(self, block_size):
        return math.ceil((self.prompt_len + self.output_len) / block_size)


def simulate(workload, policy, capacity=4, total_blocks=180, block_size=4):
    """One synthetic tick per iteration; prefill chunks of 16 tokens.
    Static: start a new cohort only when the old one has drained.
    Continuous: refill vacant slots at every iteration boundary.
    Conservative logical reservation avoids decode-time allocation failures.
    Actual physical allocation grows on demand; no preemption is modeled.
    """
    assert policy in ('static', 'continuous')
    arrivals = deque(sorted((Request(*row) for row in workload),
                            key=lambda r: (r.arrival_time, r.req_id)))
    assert all(r.max_blocks(block_size) <= total_blocks for r in arrivals)
    assert capacity > 0
    waiting, running, completed = deque(), [], []
    pool = PhysicalBlockAllocator(total_blocks, block_size)
    occupancy, idle_slots, events = [], 0, []
    t = 0
    while arrivals or waiting or running:
        while arrivals and arrivals[0].arrival_time <= t:
            waiting.append(arrivals.popleft())

        # Admit FIFO requests. A static cohort cannot refill mid-flight.
        if policy == 'continuous' or not running:
            reserved = sum(r.max_blocks(block_size) for r in running)
            while waiting and len(running) < capacity:
                r = waiting[0]
                needed = r.max_blocks(block_size)
                if reserved + needed > total_blocks:
                    break
                waiting.popleft()
                r.admitted = t
                r.prefill_left = r.prompt_len
                running.append(r)
                reserved += needed
                events.append((t, 'admit', r.req_id))

        if running:
            idle_slots += capacity - len(running)
        # Run one unit of work for each active request.
        finished = []
        for r in running:
            if r.prefill_left:
                r.prefill_left = max(0, r.prefill_left - 16)
                processed = r.prompt_len - r.prefill_left
                pool.grow(r.block_table, processed)
                if r.prefill_left:
                    continue
                # Final prefill chunk emits the first output token.
            r.tokens_generated += 1
            # A newly emitted token has not yet been fed back for KV creation.
            cached_tokens = r.total_tokens - 1
            pool.grow(r.block_table, cached_tokens)
            if r.tokens_generated == 1:
                r.first_token_time = t + 1
            if r.tokens_generated == r.output_len:
                r.finish_time = t + 1
                finished.append(r)

        # Measure occupancy before releasing completed sequences.
        occupancy.append(len(pool.refs))
        for r in finished:
            for block_id in r.block_table:
                pool.free(block_id)
            r.block_table.clear()
            running.remove(r)
            completed.append(r)
            events.append((t + 1, 'finish', r.req_id))
        assert len(pool.refs) + len(pool.free_blocks) == total_blocks
        t += 1

    assert len(completed) == len(workload)
    assert not pool.refs
    return dict(requests=completed, steps=t, occupancy=occupancy,
                idle_slots=idle_slots, events=events)


def percentile(values, p):
    """Nearest-rank percentile (not interpolation)."""
    return sorted(values)[max(0, math.ceil(p * len(values)) - 1)]


def summarize(result):
    rows = result['requests']
    ttft = [r.first_token_time - r.arrival_time for r in rows]
    tpot = [(r.finish_time - r.first_token_time) / (r.output_len - 1)
            for r in rows if r.output_len > 1]
    waits = [r.admitted - r.arrival_time for r in rows]
    output = sum(r.output_len for r in rows)
    return dict(steps=result['steps'],
                queue=round(mean(waits), 2),
                ttft_p50=percentile(ttft, .50),
                ttft_p95=percentile(ttft, .95),
                tpot_p50=percentile(tpot, .50) if tpot else None,
                tpot_p95=percentile(tpot, .95) if tpot else None,
                peak_blocks=max(result['occupancy']),
                idle_slots=result['idle_slots'],
                tokens_per_step=round(output / result['steps'], 3),
                requests_per_step=round(len(rows) / result['steps'], 4))


def prefix_cache_demo():
    """Separate demonstration: exact, full-block prefix reuse, scoped by model/tenant.
    Cache pins one reference; each sequential request borrows and releases its own.
    No eviction, timing claim, partial-block reuse or attention calculation.
    """
    pool = PhysicalBlockAllocator(32, 4)
    cache = {}
    prefix = tuple(range(64))
    key = ('toy-model', 'tenant-A', prefix)
    computed = hits = 0
    for _ in range(5):
        if key not in cache:
            blocks = []
            pool.grow(blocks, len(prefix))
            cache[key] = blocks  # cache owns the initial reference
            computed += len(prefix)
        else:
            hits += 1
        table = list(cache[key])
        for block_id in table:
            pool.retain(block_id)
        for block_id in table:
            pool.free(block_id)
    assert ('toy-model', 'tenant-B', prefix) not in cache
    pinned = len(pool.refs)
    for blocks in cache.values():
        for block_id in blocks:
            pool.free(block_id)
    cache.clear()
    assert not pool.refs
    return hits, pinned, computed, 5 * len(prefix) - computed


def main():
    # 1. Canonical memory math from Deep Dive 17.
    metrics = calculate_paged_memory([5, 7, 9])
    assert metrics == (7, 28, 21, 7)
    print('Blocks, slots, tokens, unused:', metrics)
    print(f'Internal fragmentation: {metrics[3] / metrics[1]:.1%}')
    # A real block-table allocation and reuse trace.
    pool = PhysicalBlockAllocator(3)
    a, b = [], []
    pool.grow(a, 4)
    pool.grow(b, 4)
    pool.grow(a, 5)
    print('Block tables A, B:', a, b)
    for block_id in a:
        pool.free(block_id)
    pool.grow(b, 5)
    print('B after growth and A release:', b)
    for block_id in b:
        pool.free(block_id)
    assert not pool.refs

    # 2. Canonical latency example (supplied timestamps in milliseconds).
    ttft = 145 - 100
    tpot = (345 - 145) / (20 - 1)
    assert ttft == 45 and abs(tpot - 10.53) < .01
    print(f'Canonical TTFT: {ttft} ms; TPOT: {tpot:.2f} ms/token')

    # 3. Small trace: same arrivals, same lengths, different batch policy.
    tiny = [(1, 0, 4, 2), (2, 0, 4, 5), (3, 1, 4, 2)]
    for policy in ('static', 'continuous'):
        result = simulate(tiny, policy, capacity=2, total_blocks=16)
        print(f'{policy} trace:', result['events'])
        print(f'{policy} tiny makespan:', result['steps'])

    # 4. Identical 20-request workload, generated once, replayed twice.
    rng = random.Random(42)
    workload = [(i, rng.randint(0, 49), rng.randint(10, 100),
                 rng.randint(20, 80)) for i in range(20)]
    print('Synthetic experiment (steps, NOT milliseconds):')
    for policy in ('static', 'continuous'):
        print(policy, summarize(simulate(workload, policy)))

    # 5. Cold versus warm prefix: 1 cold fill, 4 cache hits.
    prefix = prefix_cache_demo()
    assert prefix == (4, 16, 64, 256)
    print('Prefix hits, pinned blocks, computed tokens, avoided tokens:', prefix)
    print('All verification checks passed.')


if __name__ == '__main__':
    main()

```

## Captured execution output

```text
Blocks, slots, tokens, unused: (7, 28, 21, 7)
Internal fragmentation: 25.0%
Block tables A, B: [0, 2] [1]
B after growth and A release: [1, 0]
Canonical TTFT: 45 ms; TPOT: 10.53 ms/token
static trace: [(0, 'admit', 1), (0, 'admit', 2), (2, 'finish', 1), (5, 'finish', 2), (5, 'admit', 3), (7, 'finish', 3)]
static tiny makespan: 7
continuous trace: [(0, 'admit', 1), (0, 'admit', 2), (2, 'finish', 1), (2, 'admit', 3), (4, 'finish', 3), (5, 'finish', 2)]
continuous tiny makespan: 5
Synthetic experiment (steps, NOT milliseconds):
static {'steps': 390, 'queue': 159.9, 'ttft_p50': 181, 'ttft_p95': 292, 'tpot_p50': 1.0, 'tpot_p95': 1.0, 'peak_blocks': 90, 'idle_slots': 599, 'tokens_per_step': 2.338, 'requests_per_step': 0.0513}
continuous {'steps': 255, 'queue': 77.3, 'ttft_p50': 73, 'ttft_p95': 161, 'tpot_p50': 1.0, 'tpot_p95': 1.0, 'peak_blocks': 108, 'idle_slots': 59, 'tokens_per_step': 3.576, 'requests_per_step': 0.0784}
Prefix hits, pinned blocks, computed tokens, avoided tokens: (4, 16, 64, 256)
All verification checks passed.
```

## Reproduce locally

Save the Python file and run `python cw17_serving_and_scheduling.py` (Python 3.8+). All core checks passed on the execution used to capture the output.
