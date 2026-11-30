"""Paired grayscale/color data for the CUB image-colorization task."""
import torch
from PIL import ImageOps
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import RandomCrop
from torchvision.transforms import InterpolationMode
from torchvision.transforms import functional as TF

from src.data.cub_dataset import load_cub
from src.data.transforms import IMAGENET_MEAN, IMAGENET_STD
from src.training.seed import seed_worker


class ColorizationDataset(Dataset):
    """Turn each existing CUB split into (normalized grayscale, RGB target) pairs.

    Geometric transforms use identical parameters for both images so each input
    pixel stays aligned with its target. Color augmentation is intentionally
    omitted: the original RGB image is the supervision target.
    """

    def __init__(self, cub_view, image_size: int = 224, train: bool = False):
        self.split = cub_view.split
        self.indices = cub_view.indices
        self.image_size = image_size
        self.train = train
        self.resize_size = round(image_size * 256 / 224)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        row = self.split[self.indices[index]]
        rgb = row["image"].convert("RGB")
        rgb = TF.resize(rgb, self.resize_size, interpolation=InterpolationMode.BILINEAR)

        if self.train:
            top, left, height, width = RandomCrop.get_params(
                rgb, output_size=(self.image_size, self.image_size)
            )
            rgb = TF.crop(rgb, top, left, height, width)
            if torch.rand(()) < 0.5:
                rgb = TF.hflip(rgb)
            angle = float(torch.empty(()).uniform_(-15.0, 15.0))
            rgb = TF.rotate(rgb, angle, interpolation=InterpolationMode.BILINEAR)
        else:
            rgb = TF.center_crop(rgb, [self.image_size, self.image_size])

        gray = ImageOps.grayscale(rgb).convert("RGB")
        target = TF.to_tensor(rgb)  # RGB values in [0, 1]
        source = TF.to_tensor(gray)
        source = TF.normalize(source, IMAGENET_MEAN, IMAGENET_STD)
        return source, target


def build_colorization_loaders(cfg: dict) -> dict[str, DataLoader]:
    """Reuse the project's seeded CUB train/validation/test split."""
    data_cfg = cfg.get("data", {})
    # load_cub establishes the same stratified split and subset behavior as M1.
    train_view, val_view, test_view, _ = load_cub(cfg)
    size = data_cfg.get("image_size", 224)
    datasets = {
        "train": ColorizationDataset(train_view, size, train=True),
        "val": ColorizationDataset(val_view, size),
        "test": ColorizationDataset(test_view, size),
    }
    generator = torch.Generator().manual_seed(cfg["seed"])
    loader_args = {
        "batch_size": data_cfg.get("batch_size", cfg.get("train", {}).get("batch_size", 32)),
        "num_workers": data_cfg.get("num_workers", 0),
        "worker_init_fn": seed_worker,
        "generator": generator,
    }
    return {
        "train": DataLoader(datasets["train"], shuffle=True, drop_last=True, **loader_args),
        "val": DataLoader(datasets["val"], shuffle=False, **loader_args),
        "test": DataLoader(datasets["test"], shuffle=False, **loader_args),
    }
