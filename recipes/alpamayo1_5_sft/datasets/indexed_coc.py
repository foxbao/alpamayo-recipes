# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-License-Identifier: Apache-2.0

"""Dataset adapter for the workspace's indexed CoC/trajectory exports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf
from PIL import Image
from torch.utils.data import Dataset


class IndexedCocDataset(Dataset):
    """Load indexed camera frames, CoC text, and precomputed trajectories."""

    DEFAULT_PATH_REPLACEMENTS = {
        "/mnt/disk3/vla_kl/sample": "/cloud/cloud-ssd2/data/vla_kl/sample",
        "/mnt/disk3/2026_vla": "/cloud/cloud-ssd0/workspace/vla_sft/data/2026_vla",
    }

    def __init__(
        self,
        index_path: str | Path,
        tensor_root: str | Path | None = None,
        path_replacements: Mapping[str, str] | None = None,
        max_samples: int | None = None,
        model_config: Any | None = None,
        vla_preprocess_args: dict[str, Any] | None = None,
        local_dir: str | Path | None = None,
        chunk_ids: Any | None = None,
        use_default_keyframe: bool | None = None,
    ) -> None:
        del local_dir, chunk_ids, use_default_keyframe
        self.index_path = Path(index_path)
        if not self.index_path.is_file():
            raise FileNotFoundError(f"Indexed CoC JSONL does not exist: {self.index_path}")
        self.tensor_root = Path(tensor_root) if tensor_root is not None else self.index_path.parent
        replacements = path_replacements or self.DEFAULT_PATH_REPLACEMENTS
        self.path_replacements = {str(source): str(target) for source, target in dict(replacements).items()}
        self.rows = [
            json.loads(line)
            for line in self.index_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if max_samples is not None:
            if max_samples <= 0:
                raise ValueError("max_samples must be positive when provided")
            self.rows = self.rows[:max_samples]
        if not self.rows:
            raise ValueError(f"Indexed CoC JSONL is empty: {self.index_path}")
        if model_config is not None and isinstance(model_config, dict):
            model_config = OmegaConf.create(model_config)
        self.preprocess = (
            instantiate(vla_preprocess_args, model_config=model_config)
            if vla_preprocess_args is not None
            else None
        )

    def __len__(self) -> int:
        return len(self.rows)

    def _resolve_path(self, raw_path: str) -> Path:
        path = Path(raw_path)
        if path.is_file():
            return path
        raw = str(path)
        for source, target in sorted(self.path_replacements.items(), key=lambda item: -len(item[0])):
            if raw == source or raw.startswith(source + "/"):
                candidate = Path(target + raw[len(source):])
                if candidate.is_file():
                    return candidate
        raise FileNotFoundError(f"Indexed camera frame is not available: {raw_path}")

    @staticmethod
    def _load_image(path: Path) -> torch.Tensor:
        with Image.open(path) as image:
            array = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
        return torch.from_numpy(array).permute(2, 0, 1)

    def _load_npz(self, row: dict[str, Any], row_index: int) -> dict[str, torch.Tensor]:
        tensor_path = Path(row["tensors"])
        if not tensor_path.is_absolute():
            tensor_path = self.tensor_root / tensor_path
        if not tensor_path.is_file():
            raise FileNotFoundError(f"Missing trajectory tensor for row {row_index}: {tensor_path}")
        with np.load(tensor_path, allow_pickle=False) as payload:
            required = {"history_xyz", "history_rot", "future_xyz", "future_rot"}
            missing = required.difference(payload.files)
            if missing:
                raise ValueError(f"Trajectory tensor is missing {sorted(missing)}: {tensor_path}")
            tensors = {key: torch.from_numpy(np.asarray(payload[key])).float() for key in required}
            indexed_camera_ids = (
                torch.from_numpy(np.asarray(payload["camera_indices"])).to(dtype=torch.int64)
                if "camera_indices" in payload.files
                else None
            )
        for key in tensors:
            if tensors[key].ndim >= 4 and tensors[key].shape[0] == 1:
                tensors[key] = tensors[key].squeeze(0)
        if tensors["history_xyz"].ndim != 3 or tensors["future_xyz"].ndim != 3:
            shapes = {key: tuple(value.shape) for key, value in tensors.items()}
            raise ValueError(f"Unexpected trajectory shape in {tensor_path}: {shapes}")
        if indexed_camera_ids is not None:
            tensors["indexed_camera_indices"] = indexed_camera_ids
        return tensors

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.rows[index]
        camera_indices = torch.tensor(row["camera_slots"], dtype=torch.int64)
        if camera_indices.ndim != 1 or camera_indices.numel() == 0:
            raise ValueError(f"Invalid camera_slots at row {index}: {row.get('camera_slots')}")
        frame_paths = [self._resolve_path(path) for path in row["frames"]]
        if len(frame_paths) % camera_indices.numel() != 0:
            raise ValueError(f"Frame count is not divisible by camera count at row {index}")
        num_frames = len(frame_paths) // camera_indices.numel()
        image_frames = torch.stack(
            [
                torch.stack([self._load_image(path) for path in frame_paths[offset : offset + num_frames]])
                for offset in range(0, len(frame_paths), num_frames)
            ]
        )
        timestamp_values = np.asarray([float(path.stem) for path in frame_paths], dtype=np.float64).reshape(
            camera_indices.numel(), num_frames
        )
        absolute_timestamps = torch.from_numpy(np.rint(timestamp_values * 1_000_000).astype(np.int64))
        relative_timestamps = torch.from_numpy(timestamp_values - timestamp_values.min()).float()
        tensors = self._load_npz(row, index)
        indexed_camera_indices = tensors.pop("indexed_camera_indices", None)
        if indexed_camera_indices is not None and not torch.equal(indexed_camera_indices, camera_indices):
            raise ValueError(
                f"Camera IDs disagree between index and tensor at row {index}: "
                f"{camera_indices.tolist()} vs {indexed_camera_indices.tolist()}"
            )
        source_record = str(row.get("record", row.get("item_id", index)))
        item: dict[str, Any] = {
            "item_id": f"{source_record}:{row.get('t0_us', index)}",
            "source_record": source_record,
            "candidate_id": "indexed_coc",
            "t0_us": int(row["t0_us"]) if "t0_us" in row else None,
            "event_timestamp_sec": float(row["t0_us"]) / 1_000_000 if "t0_us" in row else float(timestamp_values.min()),
            "image_frames": image_frames,
            "camera_indices": camera_indices,
            "relative_timestamps": relative_timestamps,
            "absolute_timestamps": absolute_timestamps,
            "ego_history_xyz": tensors["history_xyz"],
            "ego_history_rot": tensors["history_rot"],
            "ego_future_xyz": tensors["future_xyz"],
            "ego_future_rot": tensors["future_rot"],
            "cot": str(row["cot"]),
            "label_components": ["cot", "traj_future"],
            "generation_mode": False,
        }
        if self.preprocess is not None:
            item["tokenized_data"] = self.preprocess(data=item)
        return item
