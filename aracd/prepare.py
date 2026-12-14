"""Local, non-destructive converters for ACD JSON and MAP-style CSV.

Only preprocessing semantics are shared with the historical runners; no model
or history-feature code is imported. CSV writes id_maps.json beside the five
canonical files. Its raw-ID-to-canonical-ID dictionaries are local artifacts,
not data to commit to the repository. Its hash is recorded in metadata.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Sequence

import numpy as np
import pandas as pd

from .data import PreparedData, _json_loads, _positive_int, _validate_arrays, load_prepared


_SPLITS = ("train", "valid", "test")
_INTEGER = re.compile(r"[+-]?[0-9]+\Z")
_DELIMITED_INTEGERS = re.compile(r"[+-]?[0-9]+(?:(?:\s*[,;|]\s*|\s+)[+-]?[0-9]+)*\Z")


def _ensure_output_available(dest: Path) -> None:
    if dest.is_symlink() or (dest.exists() and (not dest.is_dir() or any(dest.iterdir()))):
        raise FileExistsError("Refusing to overwrite an existing nonempty output or symlink; choose a new output directory")


def _nonnegative_int(value: object, name: str) -> int:
    if type(value) is not int or value < 0:
        raise ValueError(f"{name} must be a nonnegative exact integer")
    return value


def _source_integer(value: object, name: str, minimum: int = 0) -> int:
    """Legacy integer strings and exact numeric integers, without truncation."""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be an exact integer, not bool")
    if isinstance(value, int):
        number = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        number = int(value)
    elif isinstance(value, str) and _INTEGER.fullmatch(value.strip()):
        number = int(value.strip())
    else:
        raise ValueError(f"{name} must be an exact integer; no fractional or mixed textual IDs")
    if number < minimum:
        convention = "one-based (>= 1); zero-based or mixed bases are not accepted" if minimum == 1 else "nonnegative"
        raise ValueError(f"{name} must be {convention}")
    return number


def _probability(value: object, name: str, binary: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, str)):
        raise ValueError(f"{name} must be a finite numeric value")
    try:
        number = float(value)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"{name} must be a finite numeric value") from exc
    if not math.isfinite(number) or not 0 <= number <= 1:
        raise ValueError(f"{name} must be finite and in [0, 1]")
    if binary and number not in (0.0, 1.0):
        raise ValueError(f"{name} must be binary (exactly 0 or 1)")
    return number


def _json_bytes(value: dict) -> bytes:
    return (json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")


def _write_prepared(
    dest: Path, metadata: dict, item_q: np.ndarray,
    splits: dict[str, dict[str, np.ndarray]], *, require_affect: bool = False,
    extra_json: dict[str, dict] | None = None,
) -> PreparedData:
    """Validate before writing, reload staging, then publish without clobbering."""
    _ensure_output_available(dest)
    metadata, item_q, splits = _validate_arrays(metadata, item_q, splits, require_affect)
    extras = {name: _json_bytes(value) for name, value in (extra_json or {}).items()}
    for name, content in extras.items():
        if name != "id_maps.json":
            raise ValueError("unsupported sidecar name")
        metadata["id_maps_file"] = name
        metadata["id_maps_sha256"] = hashlib.sha256(content).hexdigest()
    metadata_bytes = _json_bytes(metadata)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".aracd-prepare-", dir=dest.parent) as temp:
        stage = Path(temp) / "prepared"
        stage.mkdir()
        (stage / "metadata.json").write_bytes(metadata_bytes)
        with (stage / "q_matrix.npy").open("wb") as handle:
            np.save(handle, item_q, allow_pickle=False)
        for name in _SPLITS:
            with (stage / f"{name}.npz").open("wb") as handle:
                np.savez_compressed(handle, **splits[name])
        for name, content in extras.items():
            (stage / name).write_bytes(content)
        prepared = load_prepared(stage, require_affect=require_affect)
        _ensure_output_available(dest)
        if dest.exists():
            # rmdir removes ONLY an empty directory, including if another writer raced us.
            dest.rmdir()
        stage.rename(dest)
    return prepared


@dataclass(frozen=True, slots=True)
class _ACDRecord:
    user: int
    item: int
    score: float
    concepts: tuple[int, ...]
    affect: tuple[float, ...]


def _normalize_record(record: object, context: str, user_id: int | None = None) -> _ACDRecord:
    if not isinstance(record, dict):
        raise ValueError(f"{context}: each interaction must be an object")
    if user_id is None:
        user_id = _source_integer(record.get("user_id"), f"{context}.user_id", 1)
    elif "user_id" in record and _source_integer(record["user_id"], f"{context}.user_id", 1) != user_id:
        raise ValueError(f"{context}: conflicting nested user_id and parent user_id")
    item_id = _source_integer(record.get("exer_id", record.get("item_id")), f"{context}.item_id", 1)
    if "exer_id" in record and "item_id" in record:
        if _source_integer(record["item_id"], f"{context}.item_id", 1) != item_id:
            raise ValueError(f"{context}: conflicting exer_id and item_id")
    codes = record.get("knowledge_code")
    if not isinstance(codes, list) or not codes:
        raise ValueError(f"{context}.knowledge_code must be a nonempty integer list")
    concepts = tuple(_source_integer(code, f"{context}.knowledge_code", 1) for code in codes)
    affect = record.get("affect")
    if not isinstance(affect, list) or len(affect) != 4:
        raise ValueError(f"{context}: complete 4D affect targets are required")
    # Deliberately retain no history, timestamps, labels-as-features, or extra fields.
    return _ACDRecord(
        user_id, item_id, _probability(record.get("score"), f"{context}.score", binary=True),
        concepts, tuple(_probability(value, f"{context}.affect") for value in affect),
    )


def _read_acd_records(path: Path, hashes: dict, allow_nested: bool) -> list[_ACDRecord]:
    content = path.read_bytes()
    hashes[path.name] = hashlib.sha256(content).hexdigest()
    raw = _json_loads(content, path.name)
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"{path.name} must contain a nonempty list")
    if not all(isinstance(record, dict) for record in raw):
        raise ValueError(f"{path.name}: records must be objects")
    nested = ["logs" in record for record in raw]
    is_nested = any(nested)
    if is_nested and (not all(nested) or not allow_nested):
        raise ValueError(f"{path.name}: mixed flat/nested records or nested training data are unsupported")
    records = []
    for row, record in enumerate(raw):
        context = f"{path.name}[{row}]"
        if not is_nested:
            records.append(_normalize_record(record, context))
            continue
        user = _source_integer(record.get("user_id"), f"{context}.user_id", 1)
        logs = record["logs"]
        if not isinstance(logs, list):
            raise ValueError(f"{context}.logs must be a list")
        for index, log in enumerate(logs):
            records.append(_normalize_record(log, f"{context}.logs[{index}]", user))
    if not records:
        raise ValueError(f"{path.name} must contain nonempty interactions")
    return records


def _read_config(src: Path, hashes: dict) -> tuple[int, int, int] | None:
    path = src / "config.txt"
    if not path.exists():
        return None
    content = path.read_bytes()
    hashes[path.name] = hashlib.sha256(content).hexdigest()
    for line in content.decode("utf-8-sig").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            line = line[1:-1]
        parts = line.split(",")
        if len(parts) != 3 or not all(_INTEGER.fullmatch(part.strip()) for part in parts):
            raise ValueError("config.txt must specify user_n,item_n,knowledge_n as three positive integers")
        values = [_positive_int(int(part), "config.txt count") for part in parts]
        return values[0], values[1], values[2]
    raise ValueError("config.txt exists but contains no counts")


def _acd_arrays(records: list[_ACDRecord]) -> dict[str, np.ndarray]:
    return {
        "user_id": np.array([record.user - 1 for record in records], dtype=np.int64),
        "item_id": np.array([record.item - 1 for record in records], dtype=np.int64),
        "score": np.array([record.score for record in records], dtype=np.float64),
        "affect": np.array([record.affect for record in records], dtype=np.float64),
    }


def prepare_acd_json(
    src: str | Path, dest: str | Path, valid_ratio: float = 0.1, seed: int = 0
) -> PreparedData:
    """Convert strictly one-based ACD IDs, preserving maxima/config counts.

    Without valid_set.json, use the historical NumPy permutation and sorted
    indices on raw training interactions only. Q unions supplied item/KC
    annotations across all splits; neither response nor affect values define Q.
    """
    src, dest = Path(src), Path(dest)
    _ensure_output_available(dest)
    seed = _nonnegative_int(seed, "seed")
    if isinstance(valid_ratio, bool) or not isinstance(valid_ratio, (int, float)) or not math.isfinite(valid_ratio) or not 0 < valid_ratio < 1:
        raise ValueError("valid_ratio must be finite and strictly between 0 and 1")
    hashes = {}
    raw_train = _read_acd_records(src / "train_set.json", hashes, allow_nested=False)
    test = _read_acd_records(src / "test_set.json", hashes, allow_nested=True)
    existing_valid = (src / "valid_set.json").exists()
    if existing_valid:
        train = raw_train
        valid = _read_acd_records(src / "valid_set.json", hashes, allow_nested=True)
    else:
        order = np.random.default_rng(seed).permutation(len(raw_train))
        valid_n = max(1, int(round(len(raw_train) * valid_ratio)))
        if valid_n >= len(raw_train):
            raise ValueError("raw train is too small for this valid_ratio: train and valid must both be nonempty")
        train = [raw_train[int(index)] for index in np.sort(order[valid_n:])]
        valid = [raw_train[int(index)] for index in np.sort(order[:valid_n])]
    all_records = train + valid + test
    config = _read_config(src, hashes)
    inferred = (
        max(record.user for record in all_records),
        max(record.item for record in all_records),
        max(max(record.concepts) for record in all_records),
    )
    user_n, item_n, knowledge_n = config or inferred
    if any(observed > count for observed, count in zip(inferred, (user_n, item_n, knowledge_n))):
        raise ValueError("ACD IDs or knowledge codes exceed config.txt counts")
    if any(count > np.iinfo(np.int64).max for count in (user_n, item_n, knowledge_n)):
        raise ValueError("ACD counts must fit in int64")
    item_q = np.zeros((item_n, knowledge_n), dtype=np.float32)
    for record in all_records:
        for code in record.concepts:
            item_q[record.item - 1, code - 1] = 1.0
    metadata = {
        "format_version": 1, "source_format": "acd_json", "synthetic": False,
        "user_n": user_n, "item_n": item_n, "knowledge_n": knowledge_n,
        "source_index_base": {"user": 1, "item": 1, "concept": 1},
        "canonical_index_base": 0, "counts_source": "config.txt" if config else "maxima_across_all_splits",
        "validation": {
            "method": "existing_valid_set" if existing_valid else "numpy_permutation_sorted_indices",
            "seed": seed, "requested_valid_ratio": valid_ratio,
            "valid_ratio_applied": not existing_valid, "raw_train_rows": len(raw_train),
        },
        "q_source": "union_of_provided_item_knowledge_annotations_across_splits_not_target_labels",
        "id_vocabulary": "one_based_offsets_preserving_source_counts_and_gaps",
        # Keep the serialized value stable for existing dataset fingerprints.
        "history_features": "ignored; Dedicated ARACD never uses history features",
        "affect_dim": 4,
        "affect_semantics": "Externally supplied affect prediction/annotation targets; not verified human emotional ground truth.",
        "source_hashes": hashes,
    }
    return _write_prepared(
        dest, metadata, item_q,
        {name: _acd_arrays(records) for name, records in zip(_SPLITS, (train, valid, test))},
        require_affect=True,
    )


def _parse_concepts(text: str, base: int, context: str) -> tuple[int, ...]:
    text = text.strip()
    if not text or len(text) > 65536:
        raise ValueError(f"{context}: expected a nonempty serialized integer list of at most 65536 characters")
    try:
        values = ast.literal_eval(text)
    except (ValueError, SyntaxError, RecursionError):
        body = text[1:-1].strip() if text.startswith("[") and text.endswith("]") else text
        if not _DELIMITED_INTEGERS.fullmatch(body):
            raise ValueError(f"{context}: invalid knowledge_code integer list") from None
        values = [int(token) for token in re.split(r"[\s,;|]+", body)]
    if type(values) is int:
        values = [values]
    if not isinstance(values, (list, tuple)) or not values or any(type(code) is not int for code in values):
        raise ValueError(f"{context}: knowledge_code must be a nonempty integer list, not strings/bools/floats")
    if any(code < base for code in values):
        raise ValueError(f"{context}: concept IDs must be >= concept_index_base={base}; no automatic base inference")
    return tuple(sorted({code - base for code in values}))


def _read_csv(path: Path, columns: tuple[str, ...], hashes: dict) -> pd.DataFrame:
    with path.open("rb") as handle:
        digest = hashlib.sha256()
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
        hashes[path.name] = digest.hexdigest()
        handle.seek(0)
        # Parsing IDs as text avoids float rounding (including IDs above 2**53).
        frame = pd.read_csv(handle, dtype=str, keep_default_na=False)
    missing = set(columns) - set(frame.columns)
    if missing:
        raise ValueError(f"{path.name}: missing columns: {', '.join(sorted(missing))}")
    if frame.empty:
        raise ValueError(f"{path.name} must be nonempty")
    return frame.loc[:, list(columns)].copy()


def prepare_csv(
    src: str | Path, dest: str | Path, seed: int = 0,
    max_train: int = 0, max_valid: int = 0, max_test: int = 0,
    concept_index_base: int = 0,
) -> PreparedData:
    """Convert existing independent splits, without automatic resplitting.

    Optional caps use pandas.sample(n=cap, random_state=seed+split_index),
    retaining its sampled order. Uncapped files keep source order. Raw user/item
    IDs are nonnegative integer text, mapped by pd.unique over sampled splits in
    train-valid-test appearance order. Q width uses the ENTIRE item.csv table.
    CSV does not read, invent, or infer affect supervision.
    """
    src, dest = Path(src), Path(dest)
    _ensure_output_available(dest)
    seed = _nonnegative_int(seed, "seed")
    if seed > 2**32 - 3:
        raise ValueError("CSV seed must be <= 2**32 - 3 so seed+split_index is a valid pandas random_state")
    if type(concept_index_base) is not int or concept_index_base not in (0, 1):
        raise ValueError("concept_index_base must explicitly be 0 or 1")
    caps = [_nonnegative_int(value, f"max_{name}") for name, value in zip(_SPLITS, (max_train, max_valid, max_test))]
    hashes, frames, sampling = {}, {}, {}
    for index, (name, cap) in enumerate(zip(_SPLITS, caps)):
        frame = _read_csv(src / f"{name}.csv", ("user_id", "item_id", "score"), hashes)
        for column in ("user_id", "item_id"):
            frame[column] = pd.Series(
                [_source_integer(value, f"{name}.csv row {row + 2} {column}") for row, value in enumerate(frame[column])],
                index=frame.index, dtype=object,
            )
        frame["score"] = [_probability(value, f"{name}.csv row {row + 2} score", binary=True) for row, value in enumerate(frame["score"])]
        original_n = len(frame)
        capped = 0 < cap < original_n
        if capped:
            frame = frame.sample(n=cap, random_state=seed + index)
        frames[name] = frame.reset_index(drop=True).copy()
        sampling[name] = {
            "max_rows": cap, "random_state": seed + index,
            "original_rows": original_n, "sampled_rows": len(frame),
            "method": "pandas.DataFrame.sample" if capped else "unchanged_source_order",
        }
    items = _read_csv(src / "item.csv", ("item_id", "knowledge_code"), hashes)
    annotations: dict[int, tuple[int, ...]] = {}
    for row, (raw_item, codes) in enumerate(items.itertuples(index=False, name=None)):
        item = _source_integer(raw_item, f"item.csv row {row + 2} item_id")
        concepts = _parse_concepts(codes, concept_index_base, f"item.csv row {row + 2}")
        if item in annotations and annotations[item] != concepts:
            raise ValueError(f"item.csv: conflicting duplicate metadata for item_id {item}")
        annotations[item] = concepts
    knowledge_n = max(max(codes) for codes in annotations.values()) + 1
    users = pd.unique(pd.concat([frames[name]["user_id"] for name in _SPLITS], ignore_index=True))
    used_items = pd.unique(pd.concat([frames[name]["item_id"] for name in _SPLITS], ignore_index=True))
    user_map = {int(raw): index for index, raw in enumerate(users)}
    item_map = {int(raw): index for index, raw in enumerate(used_items)}
    missing_items = [raw for raw in item_map if raw not in annotations]
    if missing_items:
        raise ValueError(f"item.csv missing metadata for {len(missing_items)} used item(s); first: {missing_items[:5]}")
    item_q = np.zeros((len(item_map), knowledge_n), dtype=np.float32)
    for raw, mapped in item_map.items():
        item_q[mapped, list(annotations[raw])] = 1.0
    splits = {
        name: {
            "user_id": frame["user_id"].map(user_map).to_numpy(dtype=np.int64),
            "item_id": frame["item_id"].map(item_map).to_numpy(dtype=np.int64),
            "score": frame["score"].to_numpy(dtype=np.float64),
        }
        for name, frame in frames.items()
    }
    metadata = {
        "format_version": 1, "source_format": "map_csv", "synthetic": False,
        "user_n": len(user_map), "item_n": len(item_map), "knowledge_n": knowledge_n,
        "canonical_index_base": 0, "concept_index_base": concept_index_base,
        "id_vocabulary": "transductive_union_of_sampled_train_valid_test",
        "id_mapping": "pd.unique over concatenated sampled train-valid-test, in appearance order",
        "split_protocol": "independent_existing_splits; no automatic random splitting",
        "sampling": sampling, "seed": seed,
        "q_source": "provided item.csv annotations; all item.csv concepts determine columns, sampled items determine rows",
        "affect_semantics": "No affect targets read or inferred from CSV; response-only data, unsuitable for supervised affect training.",
        "source_hashes": hashes,
    }
    return _write_prepared(
        dest, metadata, item_q, splits,
        extra_json={"id_maps.json": {
            "user_id": {str(raw): mapped for raw, mapped in user_map.items()},
            "item_id": {str(raw): mapped for raw, mapped in item_map.items()},
        }},
    )


def _print_summary(data: PreparedData) -> None:
    print(f"Prepared {data.user_n} users, {data.item_n} items, {data.knowledge_n} concepts")
    for name in _SPLITS:
        split = getattr(data, name)
        stats = data.metadata["split_statistics"][name]
        multi = stats["concepts_per_interaction"]["multi_concept"]
        print(
            f"{name}: {len(split)} interactions; affect={'present' if split.affect is not None else 'absent'}; "
            f"unseen_users_in_train={stats['unseen_users_in_train']}; "
            f"unseen_items_in_train={stats['unseen_items_in_train']}; multi_concept={multi}/{len(split)}"
        )
    print("Q concepts-per-used-item histogram:", data.metadata["q_statistics"]["used_items"]["concept_count_histogram"])
    print("SHA256 fingerprint:", data.fingerprint)
    print(data.metadata["coverage_note"])
    if data.metadata.get("synthetic"):
        print("Synthetic data; not for empirical evaluation.")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert local data to the ARACD input format")
    subparsers = parser.add_subparsers(dest="command", required=True)
    acd = subparsers.add_parser("acd-json", help="one-based ACD JSON with complete 4D affect targets")
    csv = subparsers.add_parser("csv", help="existing MAP CSV splits, without affect targets")
    for command in (acd, csv):
        command.add_argument("--input-dir", type=Path, required=True)
        command.add_argument("--output-dir", type=Path, required=True)
        command.add_argument("--seed", type=int, default=0)
    acd.add_argument("--valid-ratio", type=float, default=0.1)
    for name in _SPLITS:
        csv.add_argument(f"--max-{name}", type=int, default=0, help="0 keeps all source rows")
    csv.add_argument("--concept-index-base", type=int, choices=(0, 1), default=0, help="explicit concept base; never inferred")
    args = parser.parse_args(argv)
    try:
        if args.command == "acd-json":
            data = prepare_acd_json(args.input_dir, args.output_dir, args.valid_ratio, args.seed)
        else:
            data = prepare_csv(
                args.input_dir, args.output_dir, args.seed, args.max_train,
                args.max_valid, args.max_test, args.concept_index_base,
            )
    except (OSError, ValueError, OverflowError) as exc:
        parser.error(str(exc))
    _print_summary(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())