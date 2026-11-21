# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Small dependency-free LoRA helpers for Stage-1 VLM fine-tuning."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
import json
import warnings
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file, save_file


class LoRALinear(nn.Module):
    """A frozen linear layer with a trainable low-rank residual."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int,
        alpha: float,
        dropout: float,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be positive, got {rank}")
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"LoRA dropout must be in [0, 1), got {dropout}")

        self.base_layer = base_layer
        self.base_layer.requires_grad_(False)
        self.rank = rank
        self.alpha = float(alpha)
        self.scaling = self.alpha / self.rank
        self.dropout = nn.Dropout(dropout)

        # Match the base layer so loading/checkpointing works without a dtype cast.
        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_A = nn.Parameter(
            torch.empty(rank, base_layer.in_features, device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros(base_layer.out_features, rank, device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=5**0.5)

    @property
    def in_features(self) -> int:
        return self.base_layer.in_features

    @property
    def out_features(self) -> int:
        return self.base_layer.out_features

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        result = self.base_layer(x)
        lora_input = self.dropout(x).to(self.lora_A.dtype)
        residual = F.linear(F.linear(lora_input, self.lora_A), self.lora_B)
        return result + residual.to(result.dtype) * self.scaling

    @torch.no_grad()
    def merge(self) -> None:
        """Fold the adapter into the base layer for inference/export."""
        delta = (self.lora_B @ self.lora_A) * self.scaling
        self.base_layer.weight.add_(delta.to(self.base_layer.weight.dtype))
        self.lora_A.zero_()
        self.lora_B.zero_()


def _matches_target(name: str, target_modules: Iterable[str]) -> bool:
    return any(name == target or name.endswith(f".{target}") for target in target_modules)


def inject_lora(
    model: nn.Module,
    config: Mapping[str, Any],
) -> int:
    """Freeze ``model`` and inject LoRA into matching ``nn.Linear`` modules.

    Matching is suffix-based, so ``q_proj`` targets all Qwen attention blocks while
    leaving unrelated linear layers untouched. Returns the number of injected layers.
    """
    rank = int(config.get("rank", 8))
    alpha = float(config.get("alpha", rank * 2))
    dropout = float(config.get("dropout", 0.05))
    targets = config.get("target_modules", ["q_proj", "k_proj", "v_proj", "o_proj"])
    if isinstance(targets, str):
        targets = [targets]
    targets = list(targets)
    if not targets:
        raise ValueError("LoRA target_modules must contain at least one module name")

    model.requires_grad_(False)
    injected_modules = []
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            full_name = f"{parent_name}.{child_name}" if parent_name else child_name
            if isinstance(child, nn.Linear) and _matches_target(full_name, targets):
                setattr(parent, child_name, LoRALinear(child, rank, alpha, dropout))
                injected_modules.append(full_name)

    if not injected_modules:
        raise ValueError(f"LoRA found no matching linear layers for targets: {targets}")
    model._lora_injected_modules = tuple(injected_modules)
    return len(injected_modules)


def trainable_parameter_count(model: nn.Module) -> int:
    return sum(param.numel() for param in model.parameters() if param.requires_grad)


def lora_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Collect adapter tensors while excluding the frozen base model."""
    return {
        name: param.detach().cpu().contiguous()
        for name, param in model.named_parameters()
        if ".lora_A" in name or ".lora_B" in name
    }


def save_lora_adapter(
    model: nn.Module,
    output_dir: str | Path,
    config: Mapping[str, Any],
    base_checkpoint_path: str,
) -> None:
    """Save only LoRA tensors and metadata, never the base model or optimizer."""
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    state = lora_state_dict(model)
    if not state:
        raise ValueError("Cannot save LoRA adapter: no lora_A/lora_B parameters found")
    save_file(state, str(output_path / "adapter_model.safetensors"), metadata={"format": "pt"})
    metadata = dict(config)
    metadata.update(
        {
            "base_checkpoint_path": str(base_checkpoint_path),
            "trainable_parameters": sum(t.numel() for t in state.values()),
            "adapter_only": True,
        }
    )
    (output_path / "adapter_config.json").write_text(
        json.dumps(metadata, indent=2, sort_keys=True), encoding="utf-8"
    )


def load_lora_adapter(model: nn.Module, adapter_path: str | Path) -> None:
    """Load adapter tensors into an already-injected model."""
    adapter_file = Path(adapter_path) / "adapter_model.safetensors"
    if not adapter_file.exists():
        raise FileNotFoundError(f"Missing LoRA adapter weights: {adapter_file}")
    adapter_state = load_file(str(adapter_file), device="cpu")
    expected = {
        f"{name}.lora_{factor}"
        for name, module in model.named_modules()
        if isinstance(module, LoRALinear)
        for factor in ("A", "B")
    }
    missing = expected - adapter_state.keys()
    if missing:
        warnings.warn(
            f"LoRA adapter {adapter_file} does not contain weights for injected modules: "
            f"{', '.join(sorted(missing))}",
            stacklevel=2,
        )
    result = model.load_state_dict(adapter_state, strict=False)
    if result.unexpected_keys:
        raise ValueError(f"Unexpected LoRA adapter keys: {result.unexpected_keys}")
