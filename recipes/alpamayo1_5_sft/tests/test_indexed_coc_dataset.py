import json
from pathlib import Path

import numpy as np
from PIL import Image

from alpamayo1_5_sft.datasets.indexed_coc import IndexedCocDataset


def test_indexed_coc_dataset_loads_frames_and_exported_trajectory(tmp_path: Path) -> None:
    source_root = tmp_path / "source" / "group"
    record_root = source_root / "record"
    frame_paths = []
    for camera_index in range(2):
        camera_dir = record_root / f"camera_{camera_index}"
        camera_dir.mkdir(parents=True)
        for frame_index in range(4):
            path = camera_dir / f"100.{camera_index}{frame_index}.jpg"
            Image.new("RGB", (6, 8), (camera_index, frame_index, 20)).save(path)
            frame_paths.append(f"/export/group/record/camera_{camera_index}/{path.name}")

    tensor_root = tmp_path / "indexed"
    tensor_path = tensor_root / "tensors" / "record" / "100.npz"
    tensor_path.parent.mkdir(parents=True)
    np.savez(
        tensor_path,
        history_xyz=np.zeros((1, 1, 16, 3), dtype=np.float32),
        history_rot=np.zeros((1, 1, 16, 3, 3), dtype=np.float32),
        future_xyz=np.zeros((1, 1, 64, 3), dtype=np.float32),
        future_rot=np.zeros((1, 1, 64, 3, 3), dtype=np.float32),
        camera_indices=np.array([0, 1], dtype=np.int64),
    )
    index_path = tensor_root / "index.jsonl"
    index_path.write_text(
        json.dumps(
            {
                "record": "record",
                "t0_us": 100_000_000,
                "camera_slots": [0, 1],
                "frames": frame_paths,
                "tensors": "tensors/record/100.npz",
                "cot": "continue forward",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    dataset = IndexedCocDataset(
        index_path,
        tensor_root,
        path_replacements={"/export": str(tmp_path / "source")},
    )
    item = dataset[0]
    assert item["image_frames"].shape == (2, 4, 3, 8, 6)
    assert item["camera_indices"].tolist() == [0, 1]
    assert item["ego_history_xyz"].shape == (1, 16, 3)
    assert item["ego_future_rot"].shape == (1, 64, 3, 3)
    assert item["cot"] == "continue forward"
