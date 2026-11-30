"""Training, validation, and checkpointing for image colorization."""
import json
import math
from pathlib import Path

import torch
from torch import nn

from src.data.colorization import build_colorization_loaders
from src.models.colorizer import build_colorizer
from src.training.seed import set_seed
from src.training.tracker import build_tracker


def _pixel_metrics(model, loader, device, criterion=None, optimizer=None, scaler=None):
    training = optimizer is not None
    model.train(training)
    abs_sum = squared_sum = pixel_count = loss_sum = image_count = 0
    for source, target in loader:
        source, target = source.to(device), target.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            with torch.autocast(device_type=device.type, enabled=device.type == "cuda"):
                prediction = model(source)
                loss = criterion(prediction, target)
            if training:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        error = prediction.detach().float() - target.float()
        abs_sum += error.abs().sum().item()
        squared_sum += error.square().sum().item()
        pixel_count += target.numel()
        loss_sum += loss.detach().item() * len(source)
        image_count += len(source)
    mae = abs_sum / max(pixel_count, 1)
    mse = squared_sum / max(pixel_count, 1)
    psnr = float("inf") if mse == 0 else -10.0 * math.log10(mse)
    return {"loss": loss_sum / max(image_count, 1), "mae": mae, "psnr": psnr}


def train_colorization(cfg: dict, loaders: dict | None = None) -> dict:
    """Train the colorizer; choose and checkpoint the epoch with lowest val MAE."""
    set_seed(cfg.get("seed", 42))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if loaders is None:
        loaders = build_colorization_loaders(cfg)

    train_cfg = cfg["train"]
    tracker = build_tracker(cfg)
    model = build_colorizer(
        cfg.get("encoder_checkpoint", "outputs/checkpoints/resnet50_finetune.pt"),
        freeze_encoder=cfg.get("freeze_encoder", True),
    ).to(device)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=train_cfg.get("lr", 1e-4),
        weight_decay=train_cfg.get("weight_decay", 1e-4),
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, train_cfg["epochs"])
    )
    criterion = nn.L1Loss()
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")

    run_name = cfg.get("tracker", {}).get("run_name", "colorization")
    checkpoint_dir = Path(cfg.get("checkpoint_dir", "outputs/checkpoints"))
    history_dir = Path(cfg.get("history_dir", "outputs/history"))
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)
    best_path = checkpoint_dir / f"{run_name}.pt"
    last_path = checkpoint_dir / f"{run_name}.last.pt"
    history_path = history_dir / f"{run_name}.json"
    best_val_mae, history, start_epoch = float("inf"), [], 1

    if cfg.get("resume") and best_path.exists() and history_path.exists() and not last_path.exists():
        history = json.loads(history_path.read_text(encoding="utf-8"))
        best_val_mae = min(epoch["val"]["mae"] for epoch in history)
        tracker.finish()
        print(f"resume: {best_path} already trained, skipping")
        return {"best_val_mae": best_val_mae, "checkpoint": str(best_path),
                "history": history}

    if cfg.get("resume") and last_path.exists():
        state = torch.load(last_path, map_location=device, weights_only=True)
        model.load_state_dict(state["model_state"])
        optimizer.load_state_dict(state["optimizer_state"])
        scheduler.load_state_dict(state["scheduler_state"])
        scaler.load_state_dict(state["scaler_state"])
        history, best_val_mae = state["history"], state["best_val_mae"]
        start_epoch = state["epoch"] + 1

    tracker.log_params({"model": "resnet50_unet_decoder", "train": train_cfg,
                        "freeze_encoder": cfg.get("freeze_encoder", True)})
    try:
        for epoch in range(start_epoch, train_cfg["epochs"] + 1):
            train_metrics = _pixel_metrics(
                model, loaders["train"], device, criterion, optimizer, scaler
            )
            val_metrics = _pixel_metrics(model, loaders["val"], device, criterion)
            scheduler.step()
            record = {"epoch": epoch, "train": train_metrics, "val": val_metrics,
                      "lr": optimizer.param_groups[0]["lr"]}
            history.append(record)
            tracker.log_metrics({
                "train_loss": train_metrics["loss"], "train_mae": train_metrics["mae"],
                "train_psnr": train_metrics["psnr"], "val_loss": val_metrics["loss"],
                "val_mae": val_metrics["mae"], "val_psnr": val_metrics["psnr"],
            }, step=epoch)

            if val_metrics["mae"] < best_val_mae:
                best_val_mae = val_metrics["mae"]
                torch.save({"model_state": model.state_dict(), "config": cfg,
                            "epoch": epoch, "val_metrics": val_metrics}, best_path)
            torch.save({"model_state": model.state_dict(),
                        "optimizer_state": optimizer.state_dict(),
                        "scheduler_state": scheduler.state_dict(),
                        "scaler_state": scaler.state_dict(), "history": history,
                        "best_val_mae": best_val_mae, "epoch": epoch}, last_path)
            history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(f"epoch {epoch}/{train_cfg['epochs']} "
                  f"train_mae={train_metrics['mae']:.4f} "
                  f"val_mae={val_metrics['mae']:.4f} val_psnr={val_metrics['psnr']:.2f}")

        tracker.log_artifact(str(best_path), f"{run_name}-best")
        last_path.unlink(missing_ok=True)
        return {"best_val_mae": best_val_mae, "checkpoint": str(best_path),
                "history": history}
    finally:
        tracker.finish()
