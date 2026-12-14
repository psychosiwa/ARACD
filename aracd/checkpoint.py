"""Numeric NPZ checkpoints: no pickle, torch.load, or executable model objects."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .config import ExperimentConfig
from .model import build_model


def write_json(path: Path, value: dict | list):
    text = json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def save_checkpoint(directory: Path, state: dict, config: ExperimentConfig, data, best_epoch: int, score: float):
    arrays = {key: tensor.detach().cpu().numpy() for key, tensor in state.items()}
    temporary = directory / "best_model.tmp.npz"
    np.savez_compressed(temporary, **arrays)
    weights = directory / "best_model.npz"
    temporary.replace(weights)
    metadata = {
        "format": "aracd.numeric-state.v1", "config": config.to_dict(),
        "dimensions": {"knowledge_n": data.knowledge_n, "item_n": data.item_n, "user_n": data.user_n},
        "data_fingerprint": data.fingerprint, "best_epoch": best_epoch,
        "validation_selection_score": score,
        "weights_sha256": hashlib.sha256(weights.read_bytes()).hexdigest(),
    }
    write_json(directory / "checkpoint.json", metadata)


def load_checkpoint(directory: str | Path, data):
    directory = Path(directory)
    metadata = json.loads((directory / "checkpoint.json").read_text(encoding="utf-8"))
    if metadata.get("format") != "aracd.numeric-state.v1":
        raise ValueError("Unsupported checkpoint format; legacy pickle checkpoints are not accepted")
    if metadata.get("data_fingerprint") != data.fingerprint:
        raise ValueError("Prepared data differ from the checkpoint (including ID/Q/split metadata)")
    dimensions = {"knowledge_n": data.knowledge_n, "item_n": data.item_n, "user_n": data.user_n}
    if metadata.get("dimensions") != dimensions:
        raise ValueError("Checkpoint dimensions differ from prepared data")
    weights = directory / "best_model.npz"
    if hashlib.sha256(weights.read_bytes()).hexdigest() != metadata.get("weights_sha256"):
        raise ValueError("Checkpoint weight checksum mismatch")
    config = ExperimentConfig.from_dict(metadata["config"])
    model = build_model(config.model, item_q=data.item_q, **dimensions)
    expected = model.state_dict()
    with np.load(weights, allow_pickle=False) as archive:
        if len(archive.files) != len(set(archive.files)) or set(archive.files) != set(expected):
            raise ValueError("Checkpoint state keys differ from the configured model")
        state = {}
        for key, target in expected.items():
            array = archive[key]
            if array.dtype != target.cpu().numpy().dtype or array.shape != tuple(target.shape):
                raise ValueError(f"Wrong checkpoint tensor shape/dtype: {key}")
            if not np.isfinite(array).all():
                raise ValueError(f"Non-finite checkpoint tensor: {key}")
            state[key] = torch.from_numpy(array.copy())
    model.load_state_dict(state, strict=True)
    return model, config, metadata