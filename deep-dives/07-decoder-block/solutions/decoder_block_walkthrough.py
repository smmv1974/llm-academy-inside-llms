# Code walkthrough: Decoder Block: RMSNorm, SwiGLU, Causal Attention and Weight Tying
# Source: user-provided original 7_decoder_block_walkthrough.py
# This is the reference implementation used in the video.
# Read the original program in docs/extracted_original.py for comparison.

"""CW-7: Build a pre-norm causal decoder with RMSNorm, SwiGLU, and tied weights.
Run: python decoder_block_walkthrough.py
Requires: pip install torch
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (RMSNorm)."""
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight

class SwiGLUMLP(nn.Module):
    """SwiGLU Feed-Forward Network as used in LLaMA/Mistral."""
    def __init__(self, dim: int, intermediate_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(dim, intermediate_dim, bias=False)
        self.w_up = nn.Linear(dim, intermediate_dim, bias=False)
        self.w_down = nn.Linear(intermediate_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

class CausalSelfAttention(nn.Module):
    """Multi-Head Causal Self-Attention block."""
    def __init__(self, dim: int, num_heads: int = 2):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.head_dim = dim // num_heads
        self.qkv_proj = nn.Linear(dim, 3 * dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv_proj(x).reshape(B, T, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).reshape(B, T, C)
        return self.out_proj(out)

class TransformerDecoderBlock(nn.Module):
    """Pre-Norm Transformer Decoder Block."""
    def __init__(self, dim: int, intermediate_dim: int, num_heads: int = 2):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(dim, num_heads)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLUMLP(dim, intermediate_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pre-norm with residual addition
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x

class ToyDecoderLM(nn.Module):
    """Two-Layer Causal Language Model with Tied Weights."""
    def __init__(self, vocab_size: int = 100, dim: int = 8, intermediate_dim: int = 24, 
                 num_layers: int = 2, num_heads: int = 2, tie_weights: bool = True):
        super().__init__()
        self.tok_embeddings = nn.Embedding(vocab_size, dim)
        self.layers = nn.ModuleList([
            TransformerDecoderBlock(dim, intermediate_dim, num_heads) for _ in range(num_layers)
        ])
        self.norm_final = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        
        if tie_weights:
            self.lm_head.weight = self.tok_embeddings.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok_embeddings(idx)
        for layer in self.layers:
            x = layer(x)
        x = self.norm_final(x)
        logits = self.lm_head(x)
        return logits



# === WALKTHROUGH EXPERIMENTS: numeric, shape, parameter, gradient checks ===
if __name__ == "__main__":
    torch.manual_seed(7)  # Repeatable random initialization and token IDs.

    # Experiment 1: RMSNorm divides each component by the input root-mean-square.
    x = torch.tensor([[1.0, 3.0]])
    norm = RMSNorm(dim=2, eps=0.0)
    normalized = norm(x)
    expected = x / torch.sqrt(torch.tensor(5.0))
    assert torch.allclose(normalized, expected, atol=1e-6)
    print("RMSNorm([1, 3]):", [round(v, 6) for v in normalized[0].tolist()])

    # Experiment 2: A decoder preserves [batch, time, channels] inside blocks.
    tokens = torch.randint(0, 100, (2, 5))
    tied = ToyDecoderLM(tie_weights=True)
    untied = ToyDecoderLM(tie_weights=False)
    embeddings = tied.tok_embeddings(tokens)
    block_out = tied.layers[0](embeddings)
    logits = tied(tokens)
    assert embeddings.shape == (2, 5, 8)
    assert block_out.shape == embeddings.shape
    assert logits.shape == (2, 5, 100)
    print("Embeddings:", tuple(embeddings.shape))
    print("After one block:", tuple(block_out.shape))
    print("Logits:", tuple(logits.shape))

    # Experiment 3: Weight tying reuses one Parameter instead of duplicating it.
    tied_params = sum(p.numel() for p in tied.parameters())
    untied_params = sum(p.numel() for p in untied.parameters())
    assert (tied_params, untied_params) == (2504, 3304)
    assert tied.lm_head.weight is tied.tok_embeddings.weight
    print("Tied parameters:", tied_params)
    print("Untied parameters:", untied_params)
    print("Saved by tying:", untied_params - tied_params)
    print("Weights shared:", tied.lm_head.weight is tied.tok_embeddings.weight)

    # Experiment 4: Backprop reaches the shared embedding / output-head weight.
    tied.zero_grad(set_to_none=True)
    loss = tied(tokens).square().mean()
    loss.backward()
    grad = tied.tok_embeddings.weight.grad
    assert grad is not None and torch.isfinite(grad).all()
    assert all(p.grad is not None for p in tied.parameters())
    print("Shared embedding gradient present:", grad is not None)
    print("All trainable parameters received gradients:",
          all(p.grad is not None for p in tied.parameters()))
    print("All checks passed.")
