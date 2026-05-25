from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from src.utils import get_device, resolve_path


class ConvBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=False),
            nn.MaxPool2d(2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)

    @property
    def conv(self) -> nn.Conv2d:
        return self.block[0]


class SimpleCNN(nn.Module):
    def __init__(
        self,
        num_classes: int = 10,
        channels: tuple[int, ...] = (32, 64, 128),
        hidden_dim: int = 256,
        dropout: float = 0.5,
    ):
        super().__init__()
        self.channels = tuple(channels)
        blocks: list[nn.Module] = []
        in_channels = 3
        for out_channels in self.channels:
            blocks.append(ConvBlock(in_channels, out_channels))
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.channels[-1] * 4 * 4, hidden_dim),
            nn.ReLU(inplace=False),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)

    def gradcam_target_layer(self) -> nn.Module:
        return self.features[-1].conv


    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.01)
                nn.init.zeros_(module.bias)


def model_kwargs_from_config(config: dict | None = None) -> dict:
    model_config = (config or {}).get("model", {})
    return {
        "channels": tuple(int(v) for v in model_config.get("channels", [32, 64, 128])),
        "hidden_dim": int(model_config.get("hidden_dim", 256)),
        "dropout": float(model_config.get("dropout", 0.5)),
    }


def build_model(num_classes: int = 10, config: dict | None = None) -> SimpleCNN:
    return SimpleCNN(num_classes=num_classes, **model_kwargs_from_config(config))


def save_checkpoint(
    model: nn.Module,
    path: str | Path,
    epoch: int,
    best_val_acc: float,
    config: dict,
    class_to_idx: dict[str, int],
) -> None:
    output_path = resolve_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "best_val_acc": best_val_acc,
            "config": config,
            "class_to_idx": class_to_idx,
            "model_kwargs": model_kwargs_from_config(config),
        },
        output_path,
    )


def load_model_from_checkpoint(path: str | Path, device: torch.device | None = None) -> tuple[SimpleCNN, dict]:
    device = device or get_device()
    checkpoint_path = resolve_path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_model(num_classes=10, config=checkpoint.get("config"))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint
