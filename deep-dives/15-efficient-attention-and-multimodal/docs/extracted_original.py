"""
LLM ACADEMY — Inside the Code: CW-15
Long Context Attention Masks and Multimodal Projection in PyTorch
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

def build_attention_masks(seq_len: int, window_size: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Generates full causal mask and sliding-window causal mask."""
    if seq_len < 1 or window_size < 1:
        raise ValueError("seq_len and window_size must be positive")
    # Full causal lower-triangular mask
    full_mask = torch.tril(torch.ones(seq_len, seq_len, dtype=torch.bool))

    # Sliding-window causal mask: distance <= window_size - 1
    row_idx = torch.arange(seq_len).unsqueeze(-1)
    col_idx = torch.arange(seq_len).unsqueeze(0)
    distance = row_idx - col_idx
    window_mask = full_mask & (distance < window_size)

    return full_mask, window_mask

class MultimodalProjector(nn.Module):
    """Projects visual encoder patch features into LLM hidden dimension."""
    def __init__(self, visual_dim: int, model_dim: int):
        super().__init__()
        self.proj = nn.Sequential(
            nn.LayerNorm(visual_dim),
            nn.Linear(visual_dim, model_dim, bias=False),
            nn.GELU(),
            nn.Linear(model_dim, model_dim, bias=False)
        )

    def forward(self, visual_patches: torch.Tensor, text_embeds: torch.Tensor) -> torch.Tensor:
        # visual_patches: [batch, num_vis_tokens, visual_dim]
        # text_embeds: [batch, num_text_tokens, model_dim]
        projected_vis = self.proj(visual_patches)
        # Concatenate along sequence dimension: [batch, num_vis + num_text, model_dim]
        combined = torch.cat([projected_vis, text_embeds], dim=1)
        return combined

# Verification Suite
if __name__ == '__main__':
    torch.manual_seed(42)
    torch.set_num_threads(2)

    # 1. Canonical Worked Example: T = 8, w = 3
    T, w = 8, 3
    full_mask, window_mask = build_attention_masks(seq_len=T, window_size=w)

    print("Full mask (1 = allowed):")
    print(full_mask.int())
    print("Window mask (1 = allowed):")
    print(window_mask.int())
    full_pairs = full_mask.sum().item()
    window_pairs = window_mask.sum().item()

    print(f"Full Causal Pairs (T={T}): {full_pairs} (Theoretical: 36)")
    print(f"Sliding Window Pairs (T={T}, w={w}): {window_pairs} (Theoretical: 21)")

    assert full_pairs == 36, f"Expected 36 full pairs, got {full_pairs}"
    assert window_pairs == 21, f"Expected 21 window pairs, got {window_pairs}"
    print("Mask Pair Arithmetic Verified Successfully: 36 vs 21 pairs.")

    # 2. Multimodal Concatenation Arithmetic: 16 visual + 24 text = 40 tokens
    batch_size = 2
    num_vis = 16
    num_text = 24
    d_v = 768      # Visual encoder feature dim (e.g., CLIP-L)
    d_model = 1024  # LLM backbone dim

    projector = MultimodalProjector(visual_dim=d_v, model_dim=d_model)

    vis_features = torch.randn(batch_size, num_vis, d_v)
    text_features = torch.randn(batch_size, num_text, d_model)

    with torch.no_grad():
        projected_vis = projector.proj(vis_features)
        combined_input = projector(vis_features, text_features)
    print(f"Visual features: {list(vis_features.shape)}")
    print(f"Projected vision: {list(projected_vis.shape)}")
    print(f"Text embeddings: {list(text_features.shape)}")
    torch.testing.assert_close(combined_input[:, :num_vis], projected_vis)
    torch.testing.assert_close(combined_input[:, num_vis:], text_features)
    print(f"Combined Multimodal Tensor Shape: {list(combined_input.shape)}")
    assert combined_input.shape == (batch_size, 40, d_model), f"Expected (2, 40, 1024), got {combined_input.shape}"
    print("Multimodal Concatenation Verified: 16 visual + 24 text -> 40 total positions.")

    # 3. Connectivity sweep: distinguish two denominators.
    print("\nT     w     full      local      grid%    causal%")
    for T in (8, 64, 512, 4096):
        w = 64
        full_mask, window_mask = build_attention_masks(T, w)
        full = full_mask.sum().item()
        local = window_mask.sum().item()
        m = min(T, w)
        assert full == T * (T + 1) // 2
        assert local == m * T - m * (m - 1) // 2
        print(f"{T:4d} {w:5d} {full:9d} {local:9d} "
              f"{100*local/(T*T):8.2f} {100*local/full:9.2f}")

    # 4. Dense allocation trap: one batch, one head, FP32.
    T, head_dim = 4096, 32
    q = torch.randn(1, 1, T, head_dim)
    k = torch.randn_like(q)
    scores = q @ k.transpose(-2, -1) / head_dim**0.5
    masked_scores = scores.masked_fill(~window_mask, float("-inf"))
    for name, tensor in (("Dense scores", scores), ("Masked scores", masked_scores)):
        mib = tensor.numel() * tensor.element_size() / 2**20
        print(f"{name}: {list(tensor.shape)}, {mib:.2f} MiB")
        assert tensor.shape == (1, 1, T, T)
    # Each tensor's logical payload, not allocator peak or GPU VRAM.
    del scores, masked_scores, full_mask, window_mask, q, k

    # 5. Exact causal attention reference vs PyTorch SDPA API.
    # SDPA backend is selected by PyTorch; CPU does not prove CUDA FlashAttention.
    T, head_dim = 8, 32
    q = torch.randn(1, 1, T, head_dim)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    full_mask, _ = build_attention_masks(T, 3)
    scores = q @ k.transpose(-2, -1) / head_dim**0.5
    reference = scores.masked_fill(~full_mask, float("-inf")).softmax(dim=-1) @ v
    result = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=0.0)
    torch.testing.assert_close(reference, result, atol=1e-6, rtol=1e-5)
    print(f"SDPA output: {list(result.shape)}; reference comparison: PASS")

    # 6. Multimodal sequence cost: arithmetic, not a latency benchmark.
    text_T, combined_T = num_text, num_vis + num_text
    dense_before, dense_after = text_T**2, combined_T**2
    causal_before = text_T * (text_T + 1) // 2
    causal_after = combined_T * (combined_T + 1) // 2
    print(f"Dense score entries: {dense_before} -> {dense_after} "
          f"({dense_after/dense_before:.2f}x)")
    print(f"Causal pairs: {causal_before} -> {causal_after} "
          f"({causal_after/causal_before:.2f}x)")
    print("All checks passed.")
