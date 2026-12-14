"""Deterministic artificial data for software demonstrations, not paper metrics."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import numpy as np

from .data import PreparedData
from .prepare import _ensure_output_available, _nonnegative_int, _print_summary, _write_prepared


def generate_demo(output_dir: str | Path, seed: int = 0) -> PreparedData:
    """Write 64/16/16 synthetic interactions with balanced labels and 4D affect.

    No external data is read. Each split covers all eight artificial users and
    all six items. Repeated user-item pairs are permitted in this toy dataset;
    it is not an empirical evaluation protocol or a paper-metric reproduction.
    """
    dest = Path(output_dir)
    _ensure_output_available(dest)
    seed = _nonnegative_int(seed, "seed")
    rng = np.random.default_rng(seed)
    item_q = np.array(
        [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 1, 1]],
        dtype=np.float32,
    )
    splits = {}
    for name, size in (("train", 64), ("valid", 16), ("test", 16)):
        splits[name] = {
            "user_id": rng.permutation(np.arange(size, dtype=np.int64) % 8),
            "item_id": rng.permutation(np.arange(size, dtype=np.int64) % 6),
            "score": rng.permutation(np.arange(size) % 2).astype(np.float32),
            "affect": rng.uniform(0.0, 1.0, size=(size, 4)).astype(np.float32),
        }
    metadata = {
        "format_version": 1, "source_format": "synthetic_demo", "synthetic": True,
        "user_n": 8, "item_n": 6, "knowledge_n": 3, "affect_dim": 4,
        "canonical_index_base": 0, "seed": seed,
        "split_protocol": "independently generated balanced synthetic interactions; repeated user-item pairs allowed",
        "affect_semantics": "Artificial independent uniform 4D targets; not measured human emotional ground truth.",
        "purpose": "Software smoke tests only. Synthetic results are not paper metrics.",
        "source_hashes": {},
    }
    return _write_prepared(dest, metadata, item_q, splits, require_affect=True)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate synthetic Dedicated ARACD demo data, not paper metrics")
    parser.add_argument("--output-dir", type=Path, default=Path("data") / "demo")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    try:
        data = generate_demo(args.output_dir, args.seed)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    _print_summary(data)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())