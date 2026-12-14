"""Evaluate a numeric checkpoint against the exact prepared dataset fingerprint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .checkpoint import load_checkpoint, write_json
from .config import ExperimentConfig
from .data import load_prepared, make_loader
from .engine import evaluate_model, resolve_device


def main(argv=None):
    parser = argparse.ArgumentParser(description="Evaluate a saved Dedicated ARACD run (no pickle checkpoints)")
    parser.add_argument("--checkpoint-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", choices=["valid", "test"], default="test")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--output", type=Path, help="Optional new JSON report; will not overwrite existing files")
    args = parser.parse_args(argv)
    try:
        if args.output is not None and args.output.exists():
            raise FileExistsError("Evaluation output exists; choose a new filename")
        meta = json.loads((args.checkpoint_dir / "checkpoint.json").read_text(encoding="utf-8"))
        config = ExperimentConfig.from_dict(meta["config"])
        data = load_prepared(args.data_dir, require_affect=config.training.mode == "supervised", affect_dim=config.model.affect_latent_dim)
        model, config, metadata = load_checkpoint(args.checkpoint_dir, data)
        device = resolve_device(args.device)
        torch.set_num_threads(config.training.num_threads)
        model.to(device)
        loader = make_loader(getattr(data, args.split), data.item_q, config.training.batch_size, False)
        metrics = evaluate_model(model, loader, device, report_affect=config.training.mode == "supervised")
        result = {"split": args.split, "metrics": metrics, "best_epoch": metadata["best_epoch"], "data_fingerprint": data.fingerprint}
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.output, result)
    except (ValueError, OSError, KeyError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())