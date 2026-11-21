import torch
from torch import nn
from pathlib import Path

from alpamayo1_5_sft.models.lora import (
    LoRALinear,
    inject_lora,
    load_lora_adapter,
    save_lora_adapter,
    trainable_parameter_count,
)


def test_inject_lora_freezes_base_and_preserves_initial_output():
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(4, 6), nn.Linear(6, 3))
    inputs = torch.randn(2, 4)
    baseline = model(inputs)

    injected = inject_lora(
        model,
        {"rank": 2, "alpha": 4, "dropout": 0.0, "target_modules": ["0"]},
    )

    assert injected == 1
    assert isinstance(model[0], LoRALinear)
    assert trainable_parameter_count(model) == 2 * (4 + 6)
    torch.testing.assert_close(baseline, model(inputs), check_dtype=False)
    assert not model[0].base_layer.weight.requires_grad
    assert model[0].lora_A.requires_grad
    assert model[0].lora_B.requires_grad


def test_lora_can_target_output_head_and_learn_a_zero_row():
    class TinyVLM(nn.Module):
        def __init__(self):
            super().__init__()
            self.lm_head = nn.Linear(4, 3, bias=False)

        def forward(self, inputs):
            return self.lm_head(inputs)

    model = TinyVLM()
    with torch.no_grad():
        model.lm_head.weight[2].zero_()
    inputs = torch.tensor([[1.0, 0.5, -0.5, 2.0]])

    injected = inject_lora(
        model,
        {"rank": 2, "alpha": 4, "dropout": 0.0, "target_modules": ["lm_head"]},
    )

    assert injected == 1
    assert isinstance(model.lm_head, LoRALinear)
    before = model(inputs)[0, 2].item()
    loss = torch.nn.functional.cross_entropy(model(inputs), torch.tensor([2]))
    loss.backward()
    with torch.no_grad():
        model.lm_head.lora_B -= 0.1 * model.lm_head.lora_B.grad
    after = model(inputs)[0, 2].item()
    assert model.lm_head.base_layer.weight[2].count_nonzero().item() == 0
    assert after > before


def test_adapter_round_trip(tmp_path: Path):
    model = nn.Sequential(nn.Linear(4, 6))
    inject_lora(model, {"rank": 2, "target_modules": ["0"], "dropout": 0.0})
    with torch.no_grad():
        model[0].lora_B.fill_(1.0)
    save_lora_adapter(model, tmp_path, {"enabled": True, "rank": 2}, "/base")

    restored = nn.Sequential(nn.Linear(4, 6))
    restored[0].load_state_dict(model[0].base_layer.state_dict())
    inject_lora(restored, {"rank": 2, "target_modules": ["0"], "dropout": 0.0})
    load_lora_adapter(restored, tmp_path)
    torch.testing.assert_close(restored[0].lora_B, model[0].lora_B)
