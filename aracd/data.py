"""Validated, CPU-resident canonical data for Dedicated ARACD.

The five required files are metadata.json, q_matrix.npy, and the three
train/valid/test.npz archives. IDs in this format are zero based. Fingerprints
include the exact bytes of all five files (including metadata whitespace), not
directory names, timestamps, or unrelated sidecars. Treat prepared files as
immutable while loading/training.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import BinaryIO, cast
from zipfile import BadZipFile

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


_SPLITS = ("train", "valid", "test")
_COVERAGE_NOTE = (
    "Unseen-in-train counts describe distinct ID coverage only; they do not "
    "establish a cold-start evaluation protocol or prove cold-start performance."
)


@dataclass
class SplitData:
    """One interaction split: int64 IDs, float32 scores and optional targets."""

    user: torch.LongTensor
    item: torch.LongTensor
    score: torch.FloatTensor
    affect: torch.Tensor | None = None

    def __len__(self) -> int:
        return int(self.score.shape[0])


@dataclass
class PreparedData:
    train: SplitData
    valid: SplitData
    test: SplitData
    item_q: torch.Tensor
    user_n: int
    item_n: int
    knowledge_n: int
    fingerprint: str
    metadata: dict


def _json_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _json_loads(content: bytes, name: str) -> object:
    try:
        return json.loads(content.decode("utf-8-sig"), object_pairs_hook=_json_object)
    except (UnicodeError, ValueError) as exc:
        raise ValueError(f"{name}: invalid JSON: {exc}") from exc


def _positive_int(value: object, name: str) -> int:
    # bool subclasses int; integral floats and numeric strings are not metadata ints.
    if type(value) is not int or value <= 0:
        raise ValueError(f"{name} must be a positive exact integer (not bool/string/float)")
    return value


def _portable_metadata(value: object) -> None:
    if isinstance(value, dict):
        for key, child in value.items():
            _portable_metadata(key)
            _portable_metadata(child)
    elif isinstance(value, list):
        for child in value:
            _portable_metadata(child)
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError("metadata.json must contain only finite numbers")
    elif isinstance(value, str):
        if PurePosixPath(value).is_absolute() or PureWindowsPath(value).anchor:
            raise ValueError("metadata.json must not contain machine-specific absolute paths")


def _numeric_array(value: np.ndarray, name: str) -> np.ndarray:
    if not isinstance(value, np.ndarray) or value.dtype.kind not in "biuf":
        raise ValueError(f"{name} must be a real numeric array, without objects or strings")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} must contain only finite numbers")
    return value


def _id_array(value: np.ndarray, name: str, upper: int) -> np.ndarray:
    value = _numeric_array(value, name)
    if value.ndim != 1 or value.dtype.kind == "b":
        raise ValueError(f"{name} must be a one-dimensional array of exact integer IDs")
    if value.dtype.kind == "f" and not np.equal(value, np.floor(value)).all():
        raise ValueError(f"{name} must contain exact integer IDs; fractional IDs are invalid")
    if value.size:
        # Python-int comparisons avoid float64 rounding of int64's upper boundary.
        low, high = int(value.min()), int(value.max())
        if low < 0 or high >= upper:
            raise ValueError(f"{name} IDs must be in [0, {upper})")
        if high > np.iinfo(np.int64).max:
            raise ValueError(f"{name} IDs must fit in int64")
    return np.ascontiguousarray(value, dtype=np.int64)


def _distribution(counts: np.ndarray) -> dict:
    values, frequencies = np.unique(counts, return_counts=True)
    return {
        "total": int(counts.size),
        "empty": int(np.count_nonzero(counts == 0)),
        "single_concept": int(np.count_nonzero(counts == 1)),
        "multi_concept": int(np.count_nonzero(counts >= 2)),
        "concept_count_histogram": {
            str(int(value)): int(frequency) for value, frequency in zip(values, frequencies)
        },
    }


def _validate_arrays(
    metadata: dict,
    item_q: np.ndarray,
    splits: dict[str, dict[str, np.ndarray]],
    require_affect: bool = False,
    affect_dim: int = 4,
) -> tuple[dict, np.ndarray, dict[str, dict[str, np.ndarray]]]:
    """Shared pre-write and post-read validator; check before any lossy cast."""
    affect_dim = _positive_int(affect_dim, "affect_dim")
    if type(require_affect) is not bool:
        raise ValueError("require_affect must be a bool")
    if not isinstance(metadata, dict):
        raise ValueError("metadata.json must be a JSON object")
    _portable_metadata(metadata)
    user_n = _positive_int(metadata.get("user_n"), "metadata.user_n")
    item_n = _positive_int(metadata.get("item_n"), "metadata.item_n")
    knowledge_n = _positive_int(metadata.get("knowledge_n"), "metadata.knowledge_n")
    item_q = _numeric_array(item_q, "q_matrix.npy")
    if item_q.shape != (item_n, knowledge_n):
        raise ValueError(f"q_matrix.npy must have shape ({item_n}, {knowledge_n})")
    if not ((item_q == 0) | (item_q == 1)).all():
        raise ValueError("q_matrix.npy must be binary (exactly 0 or 1)")
    item_q = np.ascontiguousarray(item_q, dtype=np.float32)
    concept_counts = item_q.sum(axis=1, dtype=np.int64)
    normalized = {}
    for name in _SPLITS:
        if name not in splits:
            raise ValueError(f"missing split: {name}")
        arrays = splits[name]
        missing = {"user_id", "item_id", "score"} - arrays.keys()
        if missing:
            raise ValueError(f"{name}.npz missing required arrays: {', '.join(sorted(missing))}")
        user = _id_array(arrays["user_id"], f"{name}.user_id", user_n)
        item = _id_array(arrays["item_id"], f"{name}.item_id", item_n)
        score = _numeric_array(arrays["score"], f"{name}.score")
        n = user.size
        if n == 0:
            raise ValueError(f"{name} split must be nonempty")
        if item.shape != (n,) or score.shape != (n,):
            raise ValueError(f"{name}: user_id, item_id and score must have matching [N] shapes")
        if not ((score == 0) | (score == 1)).all():
            raise ValueError(f"{name}.score must be binary (exactly 0 or 1)")
        used_items = np.unique(item)
        if np.any(concept_counts[used_items] == 0):
            raise ValueError(f"{name}: every used item must have a nonempty Q row")
        normalized[name] = {
            "user_id": user,
            "item_id": item,
            "score": np.ascontiguousarray(score, dtype=np.float32),
        }
        if "affect" in arrays:
            affect = _numeric_array(arrays["affect"], f"{name}.affect")
            if affect.shape != (n, affect_dim):
                raise ValueError(f"{name}.affect must have shape ({n}, {affect_dim})")
            if np.any((affect < 0) | (affect > 1)):
                raise ValueError(f"{name}.affect values must be in [0, 1]")
            normalized[name]["affect"] = np.ascontiguousarray(affect, dtype=np.float32)
        elif require_affect:
            raise ValueError(f"{name}.npz missing affect targets required for supervised training")

    train_users = np.unique(normalized["train"]["user_id"])
    train_items = np.unique(normalized["train"]["item_id"])
    statistics = {}
    used_union = np.empty(0, dtype=np.int64)
    for name, arrays in normalized.items():
        users = np.unique(arrays["user_id"])
        items = np.unique(arrays["item_id"])
        used_union = np.union1d(used_union, items)
        statistics[name] = {
            "interactions": int(arrays["score"].size),
            "users": int(users.size),
            "items": int(items.size),
            "unseen_users_in_train": int(np.setdiff1d(users, train_users, assume_unique=True).size),
            "unseen_items_in_train": int(np.setdiff1d(items, train_items, assume_unique=True).size),
            "concepts_per_item": _distribution(concept_counts[items]),
            "concepts_per_interaction": _distribution(concept_counts[arrays["item_id"]]),
        }
    checked_metadata = dict(metadata)
    # Recompute rather than trusting possibly stale statistics supplied on disk.
    checked_metadata["split_statistics"] = statistics
    checked_metadata["q_statistics"] = {
        "all_items": _distribution(concept_counts),
        "used_items": _distribution(concept_counts[used_union]),
    }
    checked_metadata["coverage_note"] = _COVERAGE_NOTE
    return checked_metadata, item_q, normalized


def _hash_stream(handle: BinaryIO, name: str, digest) -> None:
    """Name + NUL + unsigned 8-byte big-endian size + exact bytes, in load order."""
    handle.seek(0, 2)
    size = handle.tell()
    handle.seek(0)
    digest.update(name.encode("ascii") + b"\0" + size.to_bytes(8, "big"))
    for chunk in iter(lambda: handle.read(1024 * 1024), b""):
        digest.update(chunk)
    handle.seek(0)


def load_prepared(
    data_dir: str | Path, require_affect: bool = False, affect_dim: int = 4
) -> PreparedData:
    """Load and validate canonical files, with pickle disabled and archives closed.

    Exact-valued floating ID arrays are accepted, but never truncated. Counts in
    metadata must be JSON integers. Affect, if present, is validated even when
    require_affect is False. Missing targets are never synthesized.
    """
    directory = Path(data_dir)
    digest = hashlib.sha256()
    with (directory / "metadata.json").open("rb") as handle:
        _hash_stream(handle, "metadata.json", digest)
        metadata = _json_loads(handle.read(), "metadata.json")
    if not isinstance(metadata, dict):
        raise ValueError("metadata.json must be a JSON object")
    arrays_by_split = {}
    item_q = None
    for name in ("q_matrix.npy", "train.npz", "valid.npz", "test.npz"):
        try:
            with (directory / name).open("rb") as handle:
                _hash_stream(handle, name, digest)
                loaded = np.load(handle, allow_pickle=False)
                if isinstance(loaded, np.lib.npyio.NpzFile):
                    with loaded as archive:
                        if name == "q_matrix.npy":
                            raise ValueError("expected a single NPY matrix, not an NPZ archive")
                        if len(archive.files) != len(set(archive.files)):
                            raise ValueError("duplicate array names in NPZ archive")
                        arrays_by_split[name[:-4]] = {
                            key: archive[key]
                            for key in ("user_id", "item_id", "score", "affect")
                            if key in archive.files
                        }
                elif name == "q_matrix.npy" and isinstance(loaded, np.ndarray):
                    item_q = loaded
                else:
                    raise ValueError("expected an NPZ archive")
        except (ValueError, EOFError, BadZipFile) as exc:
            raise ValueError(f"{name}: {exc}") from exc
    if item_q is None:
        raise ValueError("q_matrix.npy must contain a matrix")
    metadata, item_q, arrays_by_split = _validate_arrays(
        metadata, item_q, arrays_by_split, require_affect, affect_dim
    )
    splits = {}
    for name, arrays in arrays_by_split.items():
        splits[name] = SplitData(
            user=cast(torch.LongTensor, torch.from_numpy(arrays["user_id"])),
            item=cast(torch.LongTensor, torch.from_numpy(arrays["item_id"])),
            score=cast(torch.FloatTensor, torch.from_numpy(arrays["score"])),
            affect=torch.from_numpy(arrays["affect"]) if "affect" in arrays else None,
        )
    return PreparedData(
        train=splits["train"], valid=splits["valid"], test=splits["test"],
        item_q=torch.from_numpy(item_q), user_n=metadata["user_n"],
        item_n=metadata["item_n"], knowledge_n=metadata["knowledge_n"],
        fingerprint=digest.hexdigest(), metadata=metadata,
    )


class _InteractionDataset(Dataset):
    """Store one Q matrix; select just one item row in __getitem__."""

    def __init__(self, split: SplitData, item_q: torch.Tensor):
        if split.user.dtype != torch.int64 or split.item.dtype != torch.int64:
            raise ValueError("SplitData IDs must be int64 tensors; load with load_prepared")
        if split.score.ndim != 1 or split.user.shape != split.score.shape or split.item.shape != split.score.shape:
            raise ValueError("SplitData IDs and scores must have matching [N] shapes")
        if item_q.ndim != 2 or item_q.shape[1] == 0:
            raise ValueError("item_q must be an [item_n, knowledge_n] matrix")
        self.split = SplitData(
            cast(torch.LongTensor, split.user.detach().cpu()),
            cast(torch.LongTensor, split.item.detach().cpu()),
            cast(torch.FloatTensor, split.score.detach().cpu()),
            split.affect.detach().cpu() if split.affect is not None else None,
        )
        self.item_q = item_q.detach().cpu()

    def __len__(self) -> int:
        return len(self.split)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        item_id = self.split.item[index]
        result = {
            "user_id": self.split.user[index],
            "item_id": item_id,
            "knowledge": self.item_q[item_id],
            "score": self.split.score[index],
        }
        if self.split.affect is not None:
            result["affect"] = self.split.affect[index]
        return result


def make_loader(
    split: SplitData, item_q: torch.Tensor, batch_size: int, shuffle: bool
) -> DataLoader:
    """Dictionary batches on CPU, using the global PyTorch RNG for shuffling."""
    _positive_int(batch_size, "batch_size")
    return DataLoader(
        _InteractionDataset(split, item_q), batch_size=batch_size,
        shuffle=shuffle, num_workers=0,
    )