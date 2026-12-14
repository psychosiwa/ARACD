"""Command-line training: python -m aracd.train --help."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import ExperimentConfig
from .engine import fit


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train ARACD or ARCACD on prepared response data")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, required=True, help="Prepared canonical dataset directory")
    parser.add_argument("--output-dir", type=Path, required=True, help="New empty run directory")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--backbone", choices=["DINA", "IRT", "MIRT", "NCDM", "RCD_LITE", "SCD_LITE", "RCD", "SCD"])
    parser.add_argument("--implementation", choices=["native", "wrapper"])
    parser.add_argument("--ablation", choices=["full", "only_student_item", "only_concept", "no_residual", "backbone_only"])
    parser.add_argument("--mode", choices=["supervised", "contrastive", "response_only"])
    parser.add_argument("--seed", type=int)
    args = parser.parse_args(argv)
    try:
        config = ExperimentConfig.load(args.config)
        for key in ("device", "epochs", "mode", "seed"):
            if getattr(args, key) is not None:
                setattr(config.training, key, getattr(args, key))
        for key in ("backbone", "implementation", "ablation"):
            if getattr(args, key) is not None:
                setattr(config.model, key, getattr(args, key))
        result = fit(config, args.data_dir, args.output_dir)
    except (ValueError, OSError, FloatingPointError) as exc:
        parser.error(str(exc))
    print(json.dumps({"output_dir": str(args.output_dir), "best_epoch": result["best_epoch"], "valid": result["valid"], "test": result["test"], "synthetic": result["synthetic"]}, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())