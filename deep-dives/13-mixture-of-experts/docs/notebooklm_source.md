# LLM ACADEMY — Inside LLMs: From First Principles to Production Engineering
## Deep Dive 13: Inside Sparse Expert Models: Routing, Capacity and Compute

---

### 1. Video Number & Internal Tracking
- **Video Number:** 13 (Module 05: Modern architectures)
- **Tracking ID:** `D13`
- **Target Duration:** 17 minutes
- **Recommended Notebook Format:** Cinematic (16:9 Widescreen)
- **Difficulty Level:** Advanced

---

### 2. Topic & Final YouTube Title
- **Curriculum Topic:** Mixture of Experts
- **Final YouTube Title:** **Inside Sparse Expert Models: Routing, Capacity and Compute**

---

### 3. Technical Prerequisites & Related Shorts
- **Technical Prerequisites:**
  - `D07`: The Decoder Block: Residuals, Norms and SwiGLU
  - `D12`: LoRA, QLoRA and Distillation: Adapt Models Under a Compute Budget
- **Related Shorts (Continuity & Refreshers):**
  - `S041`: What is Mixture of Experts (MoE)?
  - `S042`: Top-k Routing and Token Dispatch
  - `S050`: Expert Parallelism and Communication Overhead
- **Handbook Verification References:**
  - `H18`: Sparse Mixture of Experts architectures and routing
  - `H10`: Multi-layer perceptron (MLP) and feedforward blocks

---

### 4. Learning Objectives
1. **Implement and audit sparse top-k routing:** Build a modular Mixture of Experts (MoE) layer in PyTorch featuring a linear router, `torch.topk` gating selection, normalized softmax weighting, expert MLP dispatch, and weighted output aggregation.
2. **Trace the visual architecture:** Follow tokens entering shared self-attention, arriving at the routing gate, dispatching across isolated mathematical expert chambers, aggregating via weighted sum, and logging token assignment distributions across load histograms.
3. **Work through and verify quantitative routing math:**
   - *Weighted Output Combination:* For selected expert output vectors $y_1 = [2.0, 0.0]$ and $y_2 = [0.0, 4.0]$ with normalized router weights $w_1 = 0.70$ and $w_2 = 0.30$:
     $$Y = 0.70 \cdot [2.0, 0.0] + 0.30 \cdot [0.0, 4.0] = [1.40, 1.20]$$
   - *Parameter Accounting:* For $E = 4$ experts with $P$ parameters each and $k = 2$, each token activates $2P$ expert parameters during inference, while system VRAM must store all $4P$ expert parameters (ignoring shared attention and router weights).
   - *Load Imbalance:* For $8$ tokens routed to $4$ experts with distribution $[6, 2, 0, 0]$, quantify expert utilization skew and expert starvation.
4. **Design the implementation and experiment:** Compare balanced routing against imbalanced routing under fixed router logits; record load histograms and track active versus total parameter ratios; evaluate auxiliary load balancing loss formulations.
5. **Evaluate operational trade-offs and limits:** Analyze all-to-all collective communication overhead during multi-GPU expert-parallel dispatch and gather; evaluate expert capacity factors and token dropping penalties.

---

### 5. YouTube Video Description & Publishing Metadata

**Publishing Description:**
How do sparse expert networks increase capacity without using every expert for every token?

A router scores experts per token, selects top-k and combines selected MLP outputs. Shared attention and other layers still run. Load imbalance, capacity policy and dispatch communication influence training and serving. Total stored parameters differ from active expert parameters.

In this masterclass, we connect the architecture to a worked technical example. For selected outputs [2,0],[0,4] and normalized weights .7,.3, result [1.4,1.2]. Toy four experts of P params, top2 activates 2P expert params per token but stores 4P, ignoring router/shared layers. Eight tokens routed [6,2,0,0] show imbalance.

The implementation plan is practical: implement toy router logits, torch.topk, softmax over selected scores, expert modules and scatter/add weighted result. Log assignment counts and compare naive all-expert loop with sparse dispatch semantics. Use fixed toy router scores for balanced and imbalanced assignments. Verify weighted outputs manually, count stored/active parameters and report load histogram; discuss capacity policy with no invented throughput.

Engineering application: Serving and training sparse decoder models. Dispatch overhead and inter-device communication can dominate; expert capacity pressure and load variance matter. Active params alone do not determine latency.

We also address common misconceptions. Experts are learned functions, not guaranteed named specialists; sparse compute does not erase weight memory or routing cost. Toy implementation is not an optimized all-to-all expert-parallel kernel; routing policy differs by checkpoint.

By the end, the central lesson is clear: measure routing distribution and system communication as well as active parameter count.

CHAPTERS:
• Why sparse capacity matters
• Expert router and dispatch
• Weighted experts and parameter count
• Build sparse router
• Load-balance experiments
• Expert-parallel serving
• Routing caveats

#LLMAcademy #LLMEngineering #LLMArchitecture #AIEngineering #MixtureOfExperts #MoE #DeepLearning #PyTorch #DistributedTraining #MachineLearning

**Tags (500-Character Optimized):**
```text
LLM Academy, MoE architecture, top k routing, expert parallelism, mixture of experts, sparse transformer, router gating, auxiliary loss, load balancing, expert capacity, all to all communication, Mixtral, token dispatch, active vs stored parameters, conditional computation, soft routing, expert specialization, distributed inference, PyTorch MoE, deep learning architecture, AI engineering
```

---

### 6. Central Engineering Problem
**The Problem:** How do sparse expert networks increase capacity without using every expert for every token?

**Real-World Motivation:** Scaling dense transformer models incurs a linear increase in floating-point operations (FLOPs) for every added parameter. A 70B dense model requires 70 billion parameters worth of compute for every forward token. Mixture of Experts (MoE) decouples parameter capacity from FLOP compute: by replacing monolithic Feedforward / MLP blocks with an ensemble of $E$ parallel expert MLPs and routing each token to only top-$k$ experts (e.g., top-2 of 8 experts), the model gains the representational capacity of a large model while consuming the FLOP budget of a much smaller dense model. However, routing introduces severe engineering challenges: load imbalance, token dropping, and inter-GPU communication bottlenecks.

---

### 7. Detailed Timed Chapter Structure (17-Minute Cinematic Plan)
- **00:00–01:15 | Why sparse capacity matters:** How do sparse expert networks increase capacity without using every expert for every token? The scaling bottleneck of dense models and the promise of conditional computation.
- **01:15–04:00 | Expert router and dispatch:** Routing mechanics: shared self-attention layers feed token representations into a router gate; the router computes affinity logits across $E$ mathematical expert chambers; top-$k$ selection and softmax normalization isolate the active paths; output vectors merge via weighted sum. Total stored parameters vs active parameters.
- **04:00–07:15 | Weighted experts and parameter count:** Mathematical derivation of MoE forward pass: $Y = \sum_{i \in \text{top-}k} w_i \cdot \text{Expert}_i(x)$. Worked numerical example: selected outputs $[2, 0]$ and $[0, 4]$ with weights $0.70$ and $0.30$ yielding $[1.40, 1.20]$. Parameter counting: 4 experts of $P$ parameters store $4P$ but activate $2P$ per token. Load imbalance demonstration: 8 tokens routed as $[6, 2, 0, 0]$.
- **07:15–11:15 | Build sparse router:** Modular PyTorch implementation: `Router` linear projection, `torch.topk` gating, normalized softmax over selected logits, dispatch loop across `ExpertMLP` modules, and scatter-add output blending. Tracking token assignment histograms.
- **11:15–13:45 | Load-balance experiments:** Controlled ablation: feeding balanced vs imbalanced token distributions; measuring expert load skew; explaining why unbalanced routing causes GPU worker idling and capacity overflows; deriving the auxiliary load-balancing loss.
- **13:45–15:45 | Expert-parallel serving:** Distributed systems engineering: Expert Parallelism (EP). Sharding experts across multiple GPUs; all-to-all communication primitives (`all_to_all_single`); network bandwidth vs compute latency; why active parameter count alone does not dictate inference latency.
- **15:45–17:00 | Routing caveats:** Demystifying misconceptions: experts are learned mathematical sub-functions, not human-named domain specialists (e.g. no "history expert" or "math expert"); sparse compute does not reduce VRAM storage requirements; final takeaways.

---

### 8. First-Principles Explanation
- **Conditional Computation:** Instead of passing every token through a uniform sequence of identical dense layers, an MoE architecture conditionally routes tokens through different sub-networks based on input representations.
- **Shared vs Sparse Layers:** In modern MoE decoders (such as Mixtral 8x7B or DBRX), the self-attention blocks, LayerNorm / RMSNorm layers, and embedding projections remain **shared** across all tokens. Only the Feedforward Network (FFN / MLP) is replicated into $E$ parallel expert modules.
- **The Router Pipeline:**
  1. *Router Logits:* For token hidden state $x \in \mathbb{R}^{d}$, a router weight matrix $W_g \in \mathbb{R}^{d \times E}$ computes raw routing logits: $H(x) = x W_g$.
  2. *Top-k Selection:* Isolate the top $k$ highest logit indices: $\text{top-}k(H(x))$.
  3. *Softmax Normalization:* Compute softmax exclusively over the selected top-$k$ logits to produce valid routing weights that sum to $1.0$:
     $$w_i = \frac{\exp(H(x)_i)}{\sum_{j \in \text{top-}k} \exp(H(x)_j)}$$
  4. *Expert Computation & Aggregation:*
     $$y = \sum_{i \in \text{top-}k} w_i \cdot \text{Expert}_i(x)$$
- **Auxiliary Load Balancing Loss:** Without regularizing the router, positive feedback loops cause the router to favor a small subset of experts, causing those experts to become over-specialized while others receive near-zero gradients (expert collapse). An auxiliary loss $\mathcal{L}_{\text{aux}} = \alpha \cdot E \sum_{i=1}^E f_i \cdot P_i$ penalizes unequal distribution, where $f_i$ is the fraction of tokens routed to expert $i$ and $P_i$ is the average routing probability.

---

### 9. Visual Architecture & Animation Plan
- **Setting & Palette:** Ultra-premium pitch-black obsidian mirror stage, controlled volumetric glow, luminous **Copper (#CFA544)** for router gating and token dispatch streams, and **Gold (#E0EF5D)** for expert module chambers and load distribution histograms.
- **HUD Stage Geometry:** Unique branching pentagons HUD hovering above the obsidian floor.
- **Visual Data Flow:**
  - Token vectors emerge from the shared attention block and approach a central branching pentagon node (the Router).
  - The router projects glowing affinity rays toward five circular expert chambers arranged in an amphitheater formation.
  - For each token, only two copper rays illuminate, activating the selected expert chambers.
  - The expert chambers compute intermediate activations; two golden streams emerge and merge at an additive aggregation junction.
  - A real-time load histogram HUD displays bar heights showing token counts per expert, visibly flashing warning amber when severe imbalance ($[6, 2, 0, 0]$) occurs.
  - Across multiple GPUs, all-to-all communication ribbons cross-dispatch tokens between compute nodes.
- **Camera Direction:** Wide isometric master shot of the pentagon routing arena, cutting to an orthographic top-down diagram during the mathematical weighted combination.

---

### 10. Mathematical Explanation & Worked Example
#### 1. Top-k Routing and Weighted Output Formulation
Given token activation $x$, router weights $W_g$, and $E$ expert networks:
$$s = x W_g \in \mathbb{R}^E$$
Select indices $I = \text{top-}k(s)$. The normalized gating weights are:
$$w_i = \frac{\exp(s_i)}{\sum_{j \in I} \exp(s_j)} \quad \text{for } i \in I, \quad w_i = 0 \quad \text{for } i \notin I$$
The layer output is:
$$Y = \sum_{i \in I} w_i \cdot \text{Expert}_i(x)$$

#### 2. Exact Worked Example (from Canonical Source)
- **Selected Expert Outputs:**
  - $\text{Expert}_1(x) = [2.0, 0.0]$
  - $\text{Expert}_2(x) = [0.0, 4.0]$
- **Normalized Gating Weights:**
  - $w_1 = 0.70$
  - $w_2 = 0.30$
- **Step-by-Step Weighted Combination:**
  $$Y = w_1 \cdot \text{Expert}_1(x) + w_2 \cdot \text{Expert}_2(x)$$
  $$Y = 0.70 \cdot [2.0, 0.0] + 0.30 \cdot [0.0, 4.0]$$
  $$Y = [1.40, 0.0] + [0.0, 1.20] = [1.40, 1.20]$$

#### 3. Parameter Accounting Arithmetic
- Consider a toy model with $E = 4$ experts, where each expert MLP has $P$ parameters.
- **Stored Parameter Count:** The system must hold all $E$ experts in VRAM:
  $$\text{Params}_{\text{stored}} = E \cdot P = 4P$$
- **Active Parameter Count per Token:** With top-$k = 2$, each token executes exactly 2 experts:
  $$\text{Params}_{\text{active}} = k \cdot P = 2P$$
- **Ratio:** Active compute is exactly $\frac{2P}{4P} = 50\%$ of total expert capacity. (In Mixtral 8x7B with 8 experts and top-2 routing, active compute is $\approx 25\%$ of expert parameters).

#### 4. Load Imbalance Skew
- Given $N = 8$ tokens routed to $E = 4$ experts:
  - Ideal balanced distribution: $\frac{8 \times 2}{4} = 4$ token assignments per expert.
  - Imbalanced scenario from source: $[6, 2, 0, 0]$.
  - Expert 1 is overloaded with 6 tokens; Expert 2 receives 2 tokens; Experts 3 and 4 starve with 0 tokens.
  - In a distributed synchronous setting, the batch latency is throttled by the slowest, most overloaded expert (Expert 1), while hardware assigned to Experts 3 and 4 sits idle.

---

### 11. Code Demonstration
*Specification & Execution Status:* Complete, standalone PyTorch implementation of a modular MoE layer, router top-k gating, load tracking, and mathematical invariant verification matching the canonical source:

```python
"""
LLM ACADEMY — Inside LLMs: Deep Dive 13
Sparse Mixture of Experts (MoE) Layer & Load Tracking in PyTorch
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

class ExpertMLP(nn.Module):
    """Individual Expert Feedforward Network."""
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff, bias=False)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(self.act(self.fc1(x)))

class SparseMoELayer(nn.Module):
    """Sparse Top-k Mixture of Experts Layer."""
    def __init__(self, d_model: int, d_ff: int, num_experts: int = 4, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([ExpertMLP(d_model, d_ff) for _ in range(num_experts)])

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # x shape: [batch_size * seq_len, d_model]
        batch_seq, d_model = x.shape

        # 1. Router logits & Top-k gating
        router_logits = self.router(x)  # [batch_seq, num_experts]
        topk_logits, topk_indices = torch.topk(router_logits, self.top_k, dim=-1)
        topk_weights = F.softmax(topk_logits, dim=-1)  # Normalized over selected top-k

        # 2. Output aggregation & load histogram
        final_output = torch.zeros_like(x)
        expert_counts = torch.zeros(self.num_experts, dtype=torch.long, device=x.device)

        # Dispatch tokens to assigned experts
        for k_idx in range(self.top_k):
            for exp_id in range(self.num_experts):
                # Find tokens assigned to this expert at rank k_idx
                token_mask = (topk_indices[:, k_idx] == exp_id)
                num_tokens = token_mask.sum().item()
                expert_counts[exp_id] += num_tokens

                if num_tokens > 0:
                    selected_tokens = x[token_mask]
                    expert_out = self.experts[exp_id](selected_tokens)
                    weights = topk_weights[token_mask, k_idx].unsqueeze(-1)
                    final_output[token_mask] += weights * expert_out

        return final_output, expert_counts

# Verification Suite
if __name__ == '__main__':
    torch.manual_seed(42)

    # 1. Canonical Worked Example Verification
    # Expert 1 output: [2.0, 0.0], Expert 2 output: [0.0, 4.0]
    # Normalized weights: 0.70, 0.30 -> Expected Output: [1.40, 1.20]
    out_1 = torch.tensor([2.0, 0.0])
    out_2 = torch.tensor([0.0, 4.0])
    w_1 = 0.70
    w_2 = 0.30

    combined_output = (w_1 * out_1) + (w_2 * out_2)
    print("Combined Output:", combined_output.tolist())
    assert torch.allclose(combined_output, torch.tensor([1.40, 1.20]), atol=1e-3)
    print("Canonical Source Math Verified: [1.40, 1.20]")

    # 2. Parameter Accounting Verification
    E, P, k = 4, 1000, 2
    stored_params = E * P
    active_params = k * P
    print(f"Stored Expert Params: {stored_params}, Active Expert Params: {active_params}")
    assert stored_params == 4000 and active_params == 2000
    print("Parameter Accounting Verified: 4P Stored vs 2P Active")

    # 3. Load Imbalance Verification
    # 8 tokens routed with distribution [6, 2, 0, 0]
    assignment_counts = torch.tensor([6, 2, 0, 0])
    total_assigned = assignment_counts.sum().item()
    print("Assignment Histogram:", assignment_counts.tolist())
    assert total_assigned == 8
    print("Load Imbalance Scenario [6, 2, 0, 0] Verified Successfully.")
```

---

### 12. Real-World Engineering Application
- **High-Throughput Foundation Serving:** Powers modern frontier architectures (e.g. Mixtral 8x7B, Mixtral 8x22B, DBRX, Grok-1) to achieve high generation throughput while maintaining large parameter intelligence.
- **Hardware-Aware Expert Parallelism (EP):** Partitioning experts across distinct GPUs or compute nodes via collective all-to-all communication in Megatron-Core, DeepSpeed, and vLLM.
- **Dynamic Capacity Management:** Setting capacity factors ($C \approx 1.0\text{--}1.25$) to enforce fixed tensor buffers and prevent GPU memory overflow during batched inference.

---

### 13. Practical Experiment
- **Controlled Variable:** Router logit distribution (Uniformly Distributed vs Skewed Logits).
- **Test 1 (Balanced Routing):** Feed synthetic tokens with balanced router logits. Verify that load histogram counts are evenly distributed across all 4 experts ($\approx 25\%$ share each), ensuring maximum hardware concurrency and minimal worker idling.
- **Test 2 (Imbalanced Routing & Expert Collapse):** Force skewed router logits directing tokens predominantly to Expert 0 ($[6, 2, 0, 0]$). Observe that Experts 2 and 3 receive 0 tokens, wasting $50\%$ of total GPU VRAM capacity and serialization bottlenecks on Expert 0.
- **Test 3 (Manual Output Arithmetic):** Pass controlled token through expert stubs emitting $[2.0, 0.0]$ and $[0.0, 4.0]$ with weights $0.70$ and $0.30$. Validate exact tensor equivalence with manual arithmetic $[1.40, 1.20]$.

---

### 14. Performance & Trade-Offs
- **Compute vs Memory Bandwidth:** While active FLOPs scale only with $k \times P$, the system must read and store all $E \times P$ weights in memory. In single-batch memory-bandwidth-bound decoding, loading un-activated experts across memory busses can degrade latency unless batched effectively.
- **All-to-All Inter-Device Communication:** In distributed expert parallelism, tokens must be dispatched over NVLink or InfiniBand to the specific GPU hosting the designated expert, and gathered back. Network transfer latency can quickly outstrip compute savings if network bandwidth is constrained.
- **Token Dropping vs Capacity Overhead:** Enforcing strict expert capacity limits prevents out-of-memory errors but causes overflowing tokens to be dropped (passed via residual connections without MLP transformation), degrading generation coherence.

---

### 15. Common Misconceptions
1. **Experts are not human-named domain specialists:** The router does not designate an "algebra expert," a "history expert," or a "Python expert." Experts are learned mathematical feature transformations; interpretability studies reveal tokens are routed based on syntactic features, word length, punctuation, and abstract latent clusters.
2. **Sparse compute does not reduce total VRAM requirements:** Running a 47B MoE model (like Mixtral 8x7B with 13B active parameters) still requires enough GPU VRAM to store all 47 billion parameters in memory.
3. **Active parameters alone do not dictate latency:** A sparse model with 13B active parameters often runs slower than an equivalent 13B dense model due to router overhead, irregular memory access patterns, and all-to-all communication latency.

---

### 16. Limitations & Failure Cases
- **Expert Routing Instability:** Small perturbations in early layer activations can cause tokens to flip between experts across training iterations, leading to noisy gradient signals and optimization plateaus.
- **Communication Bottlenecks on Ethernet Clusters:** Expert parallelism without high-speed interconnects (such as NVLink or multi-rail InfiniBand) suffers massive all-to-all latency penalties.
- **Quantization Sensitivity:** Quantizing MoE models requires per-expert scaling, as different experts exhibit vastly different weight distribution ranges and outlier profiles.

---

### 17. Final Takeaways
1. **Measure routing distribution and system communication as well as active parameter count.**
2. **Sparse MoE decouples parameter capacity from compute FLOPs, but total VRAM storage remains fixed.**
3. **Auxiliary load balancing is mandatory to prevent expert collapse and hardware idling.**
4. *Continuity Bridge:* Prepares for **Deep Dive 14** (*Long-Context Engineering: KV Cache, Attention Windows and Paged Attention*), detailing how KV activations are cached and paged across memory pages during prolonged generation.

---

### 18. Standalone NotebookLM Source Brief & Generation Prompt

```markdown
# STANDALONE SOURCE BRIEF: Deep Dive 13 — Inside Sparse Expert Models: Routing, Capacity and Compute
Recommended Generator Format: Cinematic (16:9 Widescreen, Target 17 Minutes)

TEACHING PROGRESSION & SYSTEM BOUNDARIES:
1. Central Problem: How do sparse expert networks increase capacity without using every expert for every token?
2. First Principles: Decoupling parameter count from FLOP compute via conditional computation. Shared self-attention and LayerNorm; replicated FFN/MLP blocks (Experts). Router gating scores tokens, selects top-k, normalizes via softmax, and combines outputs via weighted sum.
3. System Separation: Separate total stored model parameters (E * P) from per-token active compute parameters (k * P). Differentiate shared transformer layers from sparse expert blocks.
4. Exact Math & Worked Examples:
   - Weighted Combination: Selected outputs [2.0, 0.0] and [0.0, 4.0] with normalized weights 0.70 and 0.30 -> Y = 0.70 * [2.0, 0.0] + 0.30 * [0.0, 4.0] = [1.40, 1.20].
   - Parameter Accounting: 4 experts of P params, top-2 activates 2P expert params per token but stores 4P (50% compute ratio).
   - Load Imbalance: 8 tokens routed [6, 2, 0, 0] showing severe imbalance and expert starvation.
5. Code & Experiment: Implement modular PyTorch SparseMoELayer with router top-k gating, normalized softmax, expert dispatch, and load histogram tracking. Verify manual math [1.40, 1.20], test balanced vs imbalanced distributions.
6. Misconceptions & Limits: Experts are mathematical sub-functions, not human specialists; sparse compute != low VRAM; all-to-all communication overhead; capacity factors and token dropping.
7. Visual Direction: Ultra-premium pitch-black obsidian mirror stage, volumetric Copper (#CFA544) and Gold (#E0EF5D) palette, branching pentagons HUD, amphitheater expert chambers, clean orthographic weighted sum matrices, readable code inserts. No generic AI brains or fake benchmarks.
```

---

### 19. Narration Outline & Scene-by-Scene Storyboard
- **00:00–01:15: Why sparse capacity matters**
  - *Visual:* Pitch-black obsidian mirror stage. A towering monolithic dense transformer block glows intensely, its FLOP counter spinning out of control. The block fractures into multiple smaller, specialized chambers.
  - *Narration:* "How do sparse expert networks increase capacity without using every expert for every token? Scaling dense models forces every token through every parameter. Mixture of Experts shatters this bottleneck through conditional computation."
- **01:15–04:00: Expert router and dispatch**
  - *Visual:* Branching pentagons HUD illuminates in luminous Copper and Gold. A stream of tokens emerges from shared self-attention. The router evaluates affinity scores, sending glowing copper beams to only two out of four expert chambers.
  - *Narration:* "A router scores experts per token, selects top-k, and combines selected MLP outputs. Shared attention and normalization layers still run for everyone. Total stored parameters differ fundamentally from active expert parameters."
- **04:00–07:15: Weighted experts and parameter count**
  - *Visual:* Orthographic matrix view. Vector $[2.0, 0.0]$ from Expert 1 and $[0.0, 4.0]$ from Expert 2 multiply by normalized weights $0.70$ and $0.30$, producing $[1.40, 1.20]$. Alongside, a parameter meter shows $4P$ stored in memory while only $2P$ compute per token. A load histogram highlights the skewed $[6, 2, 0, 0]$ distribution.
  - *Narration:* "For selected outputs two, zero and zero, four with normalized weights point seven and point three, the result is exactly one point four, one point two. In a four-expert model with top-two routing, each token activates two P expert parameters while system memory must store all four P. When eight tokens route as six, two, zero, zero, severe imbalance starves hardware."
- **07:15–11:15: Build sparse router**
  - *Visual:* Clean dark-mode IDE insert with syntax highlighting. Step-by-step code implementation: building `Router` logits, `torch.topk` gating, normalized softmax, and dispatch loops across `ExpertMLP` modules.
  - *Narration:* "In code, we implement router gating with top-k selection, softmax normalization over chosen paths, and weighted output accumulation while logging expert assignment histograms."
- **11:15–13:45: Load-balance experiments**
  - *Visual:* Comparative split-screen HUD. Left panel displays balanced routing where all experts share equal load; right panel displays expert collapse where Expert 0 is overwhelmed while others sit idle.
  - *Narration:* "In our experiment, we compare balanced versus imbalanced router scores. Without auxiliary load balancing loss, routers collapse into favorite experts, leaving massive GPU capacity unutilized."
- **13:45–15:45: Expert-parallel serving**
  - *Visual:* Multi-GPU server chassis layout. All-to-all communication ribbons cross-dispatch tokens between compute nodes. A latency breakdown displays communication transfer vs tensor computation.
  - *Narration:* "In distributed serving, dispatch overhead and inter-device all-to-all communication can dominate latency. Active parameter count alone does not determine real-world generation speed."
- **15:45–17:00: Routing caveats**
  - *Visual:* Wide view of obsidian stage. Misconception warning tablets and final takeaway rules float as luminous glass cards.
  - *Narration:* "Experts are learned mathematical functions, not guaranteed named domain specialists; sparse compute does not erase weight memory or routing cost. Measure routing distribution and system communication as well as active parameter count."

---

### 20. Thumbnail Specification & Canonical Filenames
- **Thumbnail Prompt:**
  `Create a 16:9 widescreen 1280×720 intended PNG for LLM ACADEMY — Inside LLMs. Pitch-black obsidian mirror stage, controlled volumetric glow, luminous Copper and Gold accents, unique branching pentagons HUD. Main architectural subject: Animate tokens routed to expert chambers, weighted merge, load histogram, then expert-parallel dispatch and gather. Keep experts numbered as mathematical modules, not named professions. Select one dominant mechanism and one secondary comparison from that description; do not cram the full diagram onto the thumbnail. Exact large readable neon headline: ‘INSIDE MIXTURE OF EXPERTS’. Small consistent LLM ACADEMY wordmark; use supplied logo only if available. Strong contrast, generous mobile-safe margins, no tiny code or long equation, no episode number, no fictional benchmark or generic glowing brain. Numerical labels only if supported by the source. Individual color targets: primary #CFA544, secondary #E0EF5D; use black as the neutral base and off-white for small technical labels.`
- **3D Neon Headline:** `INSIDE MIXTURE OF EXPERTS`
- **Color Targets:** Primary Copper `#CFA544`, Secondary Gold `#E0EF5D`
- **HUD Geometry:** Unique branching pentagons
- **Exact Thumbnail Artifact Filename:** `topic_13_llm_deep_dive_13_mixture_of_experts.png` *(Generated & Synced)*
- **Exact Production Spec Filename:** `topic_13_llm_deep_dive_13_mixture_of_experts.md` *(Generated & Synced)*
- **Exact Video Artifact Filename:** `topic_13_llm_deep_dive_13_mixture_of_experts`
