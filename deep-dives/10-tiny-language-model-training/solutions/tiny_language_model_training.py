# Code walkthrough: Tiny Language Model Training in PyTorch
# Source: user-provided original tiny_language_model_training(1).py
# This is the reference implementation used in the video.
# Read the original program in docs/extracted_original.py for comparison.

"""
LLM ACADEMY — Inside LLMs: Deep Dive 10
Tiny Transformer Language Model Training Loop in PyTorch
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# 1. Dataset & Character Tokenizer
class CharDataset(Dataset):
    def __init__(self, text: str, seq_len: int, char_to_id: dict):
        self.seq_len = seq_len
        self.data = [char_to_id[c] for c in text if c in char_to_id]

    def __len__(self):
        return max(0, len(self.data) - self.seq_len)

    def __getitem__(self, idx):
        chunk = self.data[idx : idx + self.seq_len + 1]
        x = torch.tensor(chunk[:-1], dtype=torch.long)
        y = torch.tensor(chunk[1:], dtype=torch.long)
        return x, y

# 2. Causal Self-Attention Block
class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, seq_len: int, causal: bool = True):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.qkv_proj = nn.Linear(embed_dim, 3 * embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.causal = causal
        if causal:
            self.register_buffer('mask', torch.tril(torch.ones(seq_len, seq_len)).view(1, 1, seq_len, seq_len))

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv_proj(x).chunk(3, dim=-1)
        q = q.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.num_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        if self.causal:
            scores = scores.masked_fill(self.mask[:, :, :T, :T] == 0, float('-inf'))
        weights = F.softmax(scores, dim=-1)
        out = torch.matmul(weights, v).transpose(1, 2).contiguous().view(B, T, C)
        return self.out_proj(out)

# 3. Transformer Block
class TransformerBlock(nn.Module):
    def __init__(self, embed_dim: int, num_heads: int, seq_len: int, causal: bool = True):
        super().__init__()
        self.ln1 = nn.LayerNorm(embed_dim)
        self.attn = CausalSelfAttention(embed_dim, num_heads, seq_len, causal)
        self.ln2 = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4 * embed_dim),
            nn.GELU(),
            nn.Linear(4 * embed_dim, embed_dim)
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

# 4. Tiny Language Model
class TinyLM(nn.Module):
    def __init__(self, vocab_size: int, embed_dim: int, seq_len: int, num_layers: int = 2, causal: bool = True):
        super().__init__()
        self.tok_embed = nn.Embedding(vocab_size, embed_dim)
        self.pos_embed = nn.Embedding(seq_len, embed_dim)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, 2, seq_len, causal) for _ in range(num_layers)])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)

    def forward(self, idx):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.tok_embed(idx) + self.pos_embed(pos)
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        return self.head(x)

# 5. Training & Verification Script
if __name__ == '__main__':
    torch.manual_seed(42)
    # Verification of canonical math
    sample_prob = 0.20
    nll_loss = -math.log(sample_prob)
    assert abs(nll_loss - 1.6094) < 1e-3, f"Expected 1.6094, got {nll_loss}"
    print(f"Mathematical Invariant Verified: -ln(0.20) = {nll_loss:.4f}, PPL = {math.exp(nll_loss):.2f}")

    # Build model and test single training step
    vocab_size, embed_dim, seq_len = 16, 32, 8
    model = TinyLM(vocab_size, embed_dim, seq_len, num_layers=2, causal=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    # Synthetic batch: input [B=1, T=3], target [B=1, T=3]
    x_batch = torch.tensor([[7, 9, 4]])
    y_batch = torch.tensor([[9, 4, 2]])

    model.train()
    logits = model(x_batch) # Shape: [1, 3, 16]
    loss = F.cross_entropy(logits.view(-1, vocab_size), y_batch.view(-1))
    loss.backward()

    # Check finite gradients
    for p in model.parameters():
        if p.requires_grad:
            assert p.grad is not None and torch.isfinite(p.grad).all()

    optimizer.step()
    print(f"Initial Step Loss: {loss.item():.4f} (All gradients verified finite)")
