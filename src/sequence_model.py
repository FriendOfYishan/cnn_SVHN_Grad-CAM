from __future__ import annotations

from pathlib import Path

import torch
from torch import nn

from src.model import ConvBlock
from src.utils import get_device, resolve_path


class SequenceCNN(nn.Module):
    def __init__(
        self,
        max_digits: int = 6,
        channels: tuple[int, ...] = (32, 64, 128, 256),
        hidden_dim: int = 512,
        dropout: float = 0.4,
    ):
        super().__init__()
        self.max_digits = max_digits
        self.channels = tuple(channels)

        blocks: list[nn.Module] = []
        in_channels = 3
        for out_channels in self.channels:
            blocks.append(ConvBlock(in_channels, out_channels))
            in_channels = out_channels
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d((4, 4))
        self.embedding = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.channels[-1] * 4 * 4, hidden_dim),
            nn.ReLU(inplace=False),
            nn.Dropout(p=dropout),
        )
        self.length_head = nn.Linear(hidden_dim, max_digits + 1)
        self.digit_heads = nn.ModuleList([nn.Linear(hidden_dim, 10) for _ in range(max_digits)])
        self._initialize_weights()

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        x = self.features(x)
        x = self.pool(x)
        x = self.embedding(x)
        return {
            "length_logits": self.length_head(x),
            "digit_logits": [head(x) for head in self.digit_heads],
        }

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


def sequence_model_kwargs_from_config(config: dict | None = None) -> dict:
    model_config = (config or {}).get("sequence_model", {})
    return {
        "max_digits": int(model_config.get("max_digits", 6)),
        "channels": tuple(int(v) for v in model_config.get("channels", [32, 64, 128, 256])),
        "hidden_dim": int(model_config.get("hidden_dim", 512)),
        "dropout": float(model_config.get("dropout", 0.4)),
    }


def build_sequence_model(config: dict | None = None) -> SequenceCNN:
    return SequenceCNN(**sequence_model_kwargs_from_config(config))


def save_sequence_checkpoint(
    model: nn.Module,
    path: str | Path,
    epoch: int,
    best_exact_acc: float,
    config: dict,
) -> None:
    output_path = resolve_path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "best_exact_acc": best_exact_acc,
            "config": config,
            "model_kwargs": sequence_model_kwargs_from_config(config),
        },
        output_path,
    )


def load_sequence_model_from_checkpoint(path: str | Path, device: torch.device | None = None) -> tuple[SequenceCNN, dict]:
    device = device or get_device()
    checkpoint_path = resolve_path(path)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Sequence model checkpoint not found: {checkpoint_path}")
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    except TypeError:
        checkpoint = torch.load(checkpoint_path, map_location=device)
    model = build_sequence_model(checkpoint.get("config"))
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint


def decode_sequence(outputs: dict[str, torch.Tensor | list[torch.Tensor]]) -> tuple[list[str], list[float]]:
    length_probs = torch.softmax(outputs["length_logits"], dim=1)
    digit_logits = outputs["digit_logits"]
    assert isinstance(digit_logits, list)
    digit_probs = [torch.softmax(logits, dim=1) for logits in digit_logits]

    lengths = length_probs.argmax(dim=1)
    sequences: list[str] = []
    confidences: list[float] = []
    for row_idx, length_tensor in enumerate(lengths):
        length = int(length_tensor.item())
        digits: list[str] = []
        probs: list[float] = [float(length_probs[row_idx, length].item())]
        for pos in range(length):
            pred = int(digit_probs[pos][row_idx].argmax().item())
            digits.append(str(pred))
            probs.append(float(digit_probs[pos][row_idx, pred].item()))
        sequences.append("".join(digits))
        confidences.append(sum(probs) / max(len(probs), 1))
    return sequences, confidences
