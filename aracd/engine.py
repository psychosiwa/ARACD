"""A small training loop around the unchanged Dedicated models."""
from __future__ import annotations

import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import __version__
from .checkpoint import save_checkpoint, write_json
from .config import ExperimentConfig
from .data import load_prepared, make_loader
from .dedicated import MotivationModule
from .metrics import response_metrics, selection_score
from .model import build_model


def resolve_device(requested: str) -> torch.device:
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("device must be auto, cpu or cuda")
    if requested == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable; select cpu or auto")
    return torch.device("cuda" if requested != "cpu" and torch.cuda.is_available() else "cpu")


def configure_runtime(config):
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(config.seed)
    torch.set_num_threads(config.num_threads)
    torch.use_deterministic_algorithms(config.deterministic)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = config.deterministic


@torch.no_grad()
def evaluate_model(model, loader, device, report_affect: bool = True) -> dict:
    model.eval()
    labels, predictions = [], []
    affect_error_squared, affect_error_absolute, affect_count = 0.0, 0.0, 0
    sums = {key: 0.0 for key in ("guess", "slip", "ability_residual")}
    for batch in loader:
        # Target labels and affect are never passed into the forward method.
        pred, aux = model(batch["user_id"].to(device), batch["item_id"].to(device), batch["knowledge"].to(device), return_aux=True)
        labels.append(batch["score"].cpu().numpy())
        predictions.append(pred.cpu().numpy())
        if report_affect and "affect" in batch:
            error = aux["affect"].detach().cpu().double() - batch["affect"].double()
            if error.shape != batch["affect"].shape or not torch.isfinite(error).all():
                raise ValueError("Invalid affect prediction shape or value")
            affect_error_squared += error.square().sum().item()
            affect_error_absolute += error.abs().sum().item()
            affect_count += error.numel()
        for key in sums:
            if not torch.isfinite(aux[key]).all():
                raise ValueError(f"Non-finite output: {key}")
            sums[key] += aux[key].double().sum().item()
    if not labels:
        raise ValueError("Cannot evaluate an empty split")
    result = response_metrics(np.concatenate(labels), np.concatenate(predictions))
    result.update({key + "_mean": value / result["n"] for key, value in sums.items()})
    if affect_count:
        result.update(affect_rmse=(affect_error_squared / affect_count)**0.5, affect_mae=affect_error_absolute / affect_count)
    else:
        result.update(affect_rmse=None, affect_mae=None)
    return result


def fit(config: ExperimentConfig, data_dir: str | Path, output_dir: str | Path) -> dict:
    config.validate()
    output = Path(output_dir)
    if output.is_symlink() or (output.exists() and (not output.is_dir() or any(output.iterdir()))):
        raise FileExistsError("Output directory is not empty; choose a new run directory (no silent result reuse)")
    data = load_prepared(data_dir, require_affect=config.training.mode == "supervised", affect_dim=config.model.affect_latent_dim)
    if torch.unique(data.valid.score).numel() != 2:
        raise ValueError("Validation must contain both response classes for (ACC+AUC)/2 selection")
    device = resolve_device(config.training.device)
    configure_runtime(config.training)
    model = build_model(config.model, data.knowledge_n, data.item_n, data.user_n, data.item_q).to(device)
    loaders = {name: make_loader(getattr(data, name), data.item_q, config.training.batch_size, name == "train") for name in ("train", "valid", "test")}
    optimizer = torch.optim.Adam(model.parameters(), lr=config.training.learning_rate, weight_decay=config.training.weight_decay)
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "config.json", config.to_dict())
    write_json(output / "data_summary.json", {**data.metadata, "fingerprint": data.fingerprint})
    best_state, best_score, best_epoch = None, -float("inf"), -1
    history, stale = [], 0
    for epoch in range(config.training.epochs):
        start = time.perf_counter()
        model.train()
        totals = {"loss": 0.0, "bce": 0.0, "affect": 0.0, "contrastive": 0.0}
        batches = 0
        for batch in loaders["train"]:
            pred, aux = model(batch["user_id"].to(device), batch["item_id"].to(device), batch["knowledge"].to(device), return_aux=True)
            labels = batch["score"].to(device)
            response_loss = F.binary_cross_entropy(pred, labels)
            affect_loss = labels.new_tensor(0.0)
            contrastive_loss = labels.new_tensor(0.0)
            if config.training.mode == "supervised":
                target = batch["affect"].to(device)
                if target.shape != aux["affect"].shape:
                    raise ValueError("Affect target shape differs from model output")
                affect_loss = F.mse_loss(aux["affect"], target)
            elif config.training.mode == "contrastive":
                cap = config.training.contrastive_max_samples
                contrastive_loss = MotivationModule.contrastive_loss(aux["affect"][:cap], labels[:cap].long(), t=config.training.contrastive_temperature)
            loss = response_loss + config.training.affect_weight * affect_loss + config.training.contrastive_weight * contrastive_loss
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss; check data and loss temperature")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if config.training.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.training.grad_clip, error_if_nonfinite=True)
            optimizer.step()
            model.apply_clipper()
            for key, value in (("loss", loss), ("bce", response_loss), ("affect", affect_loss), ("contrastive", contrastive_loss)):
                totals[key] += value.detach().item()
            batches += 1
        report_affect = config.training.mode == "supervised"
        valid = evaluate_model(model, loaders["valid"], device, report_affect=report_affect)
        score = selection_score(valid)
        history.append({"epoch": epoch, "train": {k: v/batches for k, v in totals.items()}, "valid": valid, "seconds": time.perf_counter()-start})
        write_json(output / "history.json", history)
        print(f"epoch={epoch:03d} valid_acc={valid['acc']:.4f} valid_auc={valid['auc']:.4f} loss={totals['loss']/batches:.6f}", flush=True)
        if score > best_score:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_score, best_epoch, stale = score, epoch, 0
            save_checkpoint(output, best_state, config, data, best_epoch, best_score)
        else:
            stale += 1
        if config.training.patience > 0 and stale >= config.training.patience:
            break
    if best_state is None:
        raise RuntimeError("No finite validation-selected checkpoint")
    model.load_state_dict(best_state)
    # Test is evaluated only once, after model selection has finished.
    valid = evaluate_model(model, loaders["valid"], device, config.training.mode == "supervised")
    test = evaluate_model(model, loaders["test"], device, config.training.mode == "supervised")
    result = {
        "format_version": 1, "software_version": __version__, "synthetic": bool(data.metadata.get("synthetic", False)),
        "best_epoch": best_epoch, "trained_epochs": len(history), "validation_selection_score": best_score,
        "selection": "validation_only_(ACC+AUC)/2", "threshold_rule": "probability > 0.5",
        "valid": valid, "test": test, "data_fingerprint": data.fingerprint,
        "model": config.to_dict()["model"], "training": config.to_dict()["training"],
        "parameter_count": sum(p.numel() for p in model.parameters()),
        "versions": {"torch": str(torch.__version__), "numpy": str(np.__version__)}, "device": device.type,
        "note": (
            "Validation and test metrics are reported separately. "
            "Metrics from synthetic data are not empirical results."
        ),
    }
    write_json(output / "metrics.json", result)
    return result