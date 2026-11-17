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
