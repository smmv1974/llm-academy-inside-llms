"""LLM ACADEMY — Inside the Code | CW-12 | CPU-friendly PyTorch lab."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    def __init__(self, in_features, out_features, rank=2, alpha=2.0):
        super().__init__()
        self.scaling = alpha / rank
        self.base_linear = nn.Linear(in_features, out_features, bias=False)
        self.base_linear.weight.requires_grad_(False)
        self.lora_A = nn.Parameter(torch.empty(in_features, rank))
        self.lora_B = nn.Parameter(torch.zeros(rank, out_features))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x):
        # TODO: Add the scaled low-rank update x @ A @ B to the frozen linear layer output.
        raise NotImplementedError("Implement LoRALinear.forward")

    def merged_linear(self):
        # Return a separate layer: no double application of the adapter.
        merged = nn.Linear(self.base_linear.in_features,
                           self.base_linear.out_features, bias=False,
                           device=self.base_linear.weight.device,
                           dtype=self.base_linear.weight.dtype)
        with torch.no_grad():
            merged.weight.copy_(self.base_linear.weight +
                                self.scaling * (self.lora_A @ self.lora_B).T)
        return merged.eval()


def parameter_audit(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, total - trainable, trainable


def gradient_demo():
    layer = LoRALinear(8, 8)
    print('Total, frozen, trainable:', parameter_audit(layer))
    assert parameter_audit(layer) == (96, 64, 32)
    x = torch.randn(2, 8)
    assert torch.equal(layer(x), layer.base_linear(x))
    optimizer = torch.optim.AdamW([p for p in layer.parameters() if p.requires_grad], lr=0.03)
    for step in range(2):
        optimizer.zero_grad(set_to_none=True)
        loss = layer(x).square().mean()
        loss.backward()
        assert layer.base_linear.weight.grad is None
        for p in (layer.lora_A, layer.lora_B):
            assert p.grad is not None and torch.isfinite(p.grad).all()
        print(f'Step {step}: base grad=None; A norm={layer.lora_A.grad.norm():.6f}; B norm={layer.lora_B.grad.norm():.6f}')
        optimizer.step()
    error = (layer(x) - layer.merged_linear()(x)).abs().max().item()
    print(f'Merge max absolute error: {error:.8f}')
    torch.testing.assert_close(layer(x), layer.merged_linear()(x), atol=1e-6, rtol=1e-6)


def train_experiment():
    # Same starting base, target, training data and held-out data for all runs.
    base = torch.randn(8, 8) * 0.2
    target = base + torch.randn(8, 8) * 0.3  # generally full-rank update
    x_train, x_test = torch.randn(256, 8), torch.randn(128, 8)
    y_train, y_test = x_train @ target.T, x_test @ target.T
    for rank in (None, 2, 8):
        model = nn.Linear(8, 8, bias=False) if rank is None else LoRALinear(8, 8, rank, rank)
        with torch.no_grad():
            (model if rank is None else model.base_linear).weight.copy_(base)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.03, weight_decay=0)
        for _ in range(200):
            optimizer.zero_grad(set_to_none=True)
            loss = F.mse_loss(model(x_train), y_train)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            train_loss = F.mse_loss(model(x_train), y_train).item()
            test_loss = F.mse_loss(model(x_test), y_test).item()
        moments = sum(s[k].numel() * s[k].element_size() for s in optimizer.state.values() for k in ('exp_avg', 'exp_avg_sq'))
        print(f'{"Full" if rank is None else f"LoRA r={rank}"}: trainable={parameter_audit(model)[2]}, train MSE={train_loss:.6f}, test MSE={test_loss:.6f}, AdamW moment bytes={moments}')


def distillation_demo():
    teacher = torch.tensor([[3.0, 1.0, -1.0]])
    student = torch.tensor([[1.0, 0.5, -0.5]], requires_grad=True)
    labels = torch.tensor([0])
    T, lam = 2.0, 0.5
    soft_targets = F.softmax(teacher / T, dim=-1)
    kd = F.kl_div(F.log_softmax(student / T, dim=-1), soft_targets, reduction='batchmean') * T**2
    ce = F.cross_entropy(student, labels)
    loss = (1 - lam) * ce + lam * kd
    loss.backward()
    print(f'Teacher soft targets: {soft_targets.tolist()}')
    print(f'CE={ce.item():.6f}, scaled KL={kd.item():.6f}, blended loss={loss.item():.6f}')


if __name__ == '__main__':
    torch.manual_seed(42)
    torch.set_num_threads(1)
    gradient_demo()
    train_experiment()
    distillation_demo()
