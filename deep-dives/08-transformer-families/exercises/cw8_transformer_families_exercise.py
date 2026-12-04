# STUDENT EXERCISE — Transformer Families: Encoder, Decoder and Cross-Attention
# Fill in the TODOs, then run tests/student_checks.py.
# Some demonstrations will fail until the required functions are complete.

"""
LLM ACADEMY — Deep Dive 08: Transformer Families
Modular PyTorch implementation of visibility matrices, task heads, and cross-attention.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

class TransformerFamilyDemo(nn.Module):
    def __init__(self, d_model: int = 16, n_heads: int = 2, num_classes: int = 4, vocab_size: int = 50):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        # 1. Encoder Task Head: Sequence Classification
        self.cls_head = nn.Linear(d_model, num_classes)

        # 2. Decoder Task Head: Causal Language Modeling
        self.lm_head = nn.Linear(d_model, vocab_size)

        # 3. Cross-Attention Projections
        self.W_q = nn.Linear(d_model, d_model, bias=False)
        self.W_k = nn.Linear(d_model, d_model, bias=False)
        self.W_v = nn.Linear(d_model, d_model, bias=False)
        self.W_o = nn.Linear(d_model, d_model, bias=False)

    @staticmethod
    def get_visibility_masks(S: int, T: int):
        # Bidirectional encoder mask (all ones)
        # TODO: Implement TransformerFamilyDemo.get_visibility_masks. Follow the requirements in ../docs/lesson_notes.md
        raise NotImplementedError("Implement TransformerFamilyDemo.get_visibility_masks")

    def forward_encoder_cls(self, x_enc: torch.Tensor) -> torch.Tensor:
        # x_enc: [B, S, d_model]
        # Pool first token (CLS) representation
        # TODO: Implement TransformerFamilyDemo.forward_encoder_cls. Follow the requirements in ../docs/lesson_notes.md
        raise NotImplementedError("Implement TransformerFamilyDemo.forward_encoder_cls")

    def forward_decoder_lm(self, x_dec: torch.Tensor) -> torch.Tensor:
        # x_dec: [B, T, d_model]
        # TODO: Implement TransformerFamilyDemo.forward_decoder_lm. Follow the requirements in ../docs/lesson_notes.md
        raise NotImplementedError("Implement TransformerFamilyDemo.forward_decoder_lm")

    def forward_cross_attention(self, x_target: torch.Tensor, x_source: torch.Tensor) -> torch.Tensor:
        # x_target: [B, T, d_model]
        # x_source: [B, S, d_model]
        # TODO: Implement TransformerFamilyDemo.forward_cross_attention. Follow the requirements in ../docs/lesson_notes.md
        raise NotImplementedError("Implement TransformerFamilyDemo.forward_cross_attention")

# --- Verification & Test Harness ---
if __name__ == "__main__":
    torch.manual_seed(42)
    B, S, T, d = 1, 5, 3, 16
    model = TransformerFamilyDemo(d_model=d, n_heads=2, num_classes=4, vocab_size=50)

    # 1. Test Visibility Masks
    M_enc, M_dec, M_cross = model.get_visibility_masks(S=5, T=3)
    print("Encoder Visibility Mask Shape:", M_enc.shape)
    print("Decoder Causal Mask Shape:", M_dec.shape)
    print("Cross-Attention Mask Shape:", M_cross.shape)

    # 2. Test Task Heads
    x_source = torch.randn(B, S, d)
    x_target = torch.randn(B, T, d)

    cls_logits = model.forward_encoder_cls(x_source)
    lm_logits = model.forward_decoder_lm(x_target)
    cross_out, cross_scores = model.forward_cross_attention(x_target, x_source)

    print("\nExecution Shape Verification:")
    print(f"Classification Logits: {cls_logits.shape} (Expected: [1, 4])")
    print(f"LM Logits: {lm_logits.shape} (Expected: [1, 3, 50])")
    print(f"Cross-Attention Score Matrix: {cross_scores.shape} (Expected: [1, 2, 3, 5])")
    print(f"Cross-Attention Output: {cross_out.shape} (Expected: [1, 3, 16])")
    assert cross_out.shape == (B, T, d), "Target length invariant failed!"
    print("\nAll mathematical tensor invariants verified successfully.")
