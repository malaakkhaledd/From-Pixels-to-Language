"""Test-set metrics and visual examples for colorization checkpoints."""
import json
from pathlib import Path

import torch
from torch import nn
from torchvision.utils import make_grid, save_image

from src.data.colorization import build_colorization_loaders
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from src.models.colorizer import build_colorizer
from src.training.colorization_trainer import _pixel_metrics


def evaluate_colorization(checkpoint_path: str, name: str | None = None) -> dict:
    checkpoint_path = Path(checkpoint_path)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    cfg = checkpoint["config"]
    loaders = build_colorization_loaders(cfg)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_colorizer(
        cfg.get("encoder_checkpoint", "outputs/checkpoints/resnet50_finetune.pt"),
        freeze_encoder=False,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    metrics = _pixel_metrics(model, loaders["test"], device, criterion=nn.L1Loss())

    source, target = next(iter(loaders["test"]))
    with torch.inference_mode():
        prediction = model(source.to(device)).cpu().clamp(0, 1)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    gray = (source[:4] * std + mean).clamp(0, 1)
    examples = torch.cat((gray, prediction[:4], target[:4]), dim=0)

    name = name or checkpoint_path.stem
    eval_dir, figure_dir = Path("outputs/eval"), Path("outputs/figures")
    eval_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / f"{name}.json").write_text(
        json.dumps({"name": name, "split": "CUB test", "metrics": metrics}, indent=2),
        encoding="utf-8",
    )
    save_image(make_grid(examples, nrow=min(4, len(source))),
               figure_dir / f"{name}_examples.png")
    return metrics
