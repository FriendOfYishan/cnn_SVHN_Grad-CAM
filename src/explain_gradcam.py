from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torchvision import datasets

from src.dataset import build_eval_transform
from src.model import load_model_from_checkpoint
from src.utils import configure_logging, get_device, load_config, resolve_path


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self.forward_handle = target_layer.register_forward_hook(self._save_activation)
        self.backward_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module, _inputs, output):
        self.activations = output.detach()

    def _save_gradient(self, _module, _grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def close(self) -> None:
        self.forward_handle.remove()
        self.backward_handle.remove()

    def generate(self, input_tensor: torch.Tensor, class_idx: int | None = None) -> tuple[np.ndarray, int, float]:
        self.model.zero_grad(set_to_none=True)
        logits = self.model(input_tensor)
        probs = torch.softmax(logits, dim=1)
        if class_idx is None:
            class_idx = int(logits.argmax(dim=1).item())
        confidence = float(probs[0, class_idx].item())
        score = logits[:, class_idx].sum()
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations or gradients.")

        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=input_tensor.shape[-2:], mode="bilinear", align_corners=False)
        cam = cam.squeeze().cpu().numpy()
        cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)
        return cam, class_idx, confidence


def overlay_heatmap(image: Image.Image, heatmap: np.ndarray, alpha: float = 0.45) -> Image.Image:
    image = image.convert("RGB").resize((heatmap.shape[1], heatmap.shape[0]), Image.Resampling.LANCZOS)
    image_np = np.asarray(image).astype(np.float32) / 255.0
    color_map = plt.get_cmap("jet")(heatmap)[..., :3]
    overlay = (1.0 - alpha) * image_np + alpha * color_map
    overlay = np.clip(overlay * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(overlay)


def save_grid(images: list[Image.Image], titles: list[str], output_path: Path, columns: int = 4) -> None:
    if not images:
        return
    rows = int(np.ceil(len(images) / columns))
    plt.figure(figsize=(columns * 2.4, rows * 2.6))
    for idx, image in enumerate(images):
        ax = plt.subplot(rows, columns, idx + 1)
        ax.imshow(image)
        ax.set_title(titles[idx], fontsize=9)
        ax.axis("off")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def balanced_samples(dataset: datasets.ImageFolder, sample_count: int) -> list[tuple[str, int]]:
    by_class: dict[int, list[str]] = {}
    for path, label in dataset.samples:
        by_class.setdefault(label, []).append(path)

    selected: list[tuple[str, int]] = []
    class_ids = sorted(by_class)
    while len(selected) < sample_count:
        added = False
        for class_id in class_ids:
            class_paths = by_class[class_id]
            position = sum(1 for _path, label in selected if label == class_id)
            if position < len(class_paths):
                selected.append((class_paths[position], class_id))
                added = True
                if len(selected) >= sample_count:
                    break
        if not added:
            break
    return selected


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Grad-CAM visualizations for SVHN test images.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default=None)
    parser.add_argument("--num-examples", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    logger = configure_logging("outputs/logs", "gradcam")
    device = get_device()
    model_path = args.model or config["paths"]["model_path"]
    model, _checkpoint = load_model_from_checkpoint(model_path, device=device)
    gradcam = GradCAM(model, model.gradcam_target_layer())

    image_size = int(config["data"]["image_size"])
    mean = [float(v) for v in config["data"]["mean"]]
    std = [float(v) for v in config["data"]["std"]]
    transform = build_eval_transform(image_size, mean, std)

    test_root = resolve_path(config["paths"]["processed_dir"]) / "test"
    dataset = datasets.ImageFolder(test_root)
    sample_count = args.num_examples or int(config["gradcam"]["num_examples"])
    alpha = float(config["gradcam"]["alpha"])
    output_dir = resolve_path(config["paths"]["outputs_dir"]) / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)

    overlays: list[Image.Image] = []
    titles: list[str] = []
    try:
        for idx, (path, true_label) in enumerate(balanced_samples(dataset, sample_count)):
            image = Image.open(path).convert("RGB")
            input_tensor = transform(image).unsqueeze(0).to(device)
            heatmap, pred_label, confidence = gradcam.generate(input_tensor)
            overlay = overlay_heatmap(image, heatmap, alpha=alpha)
            output_path = output_dir / f"gradcam_digit_{idx}_{pred_label}.png"
            overlay.save(output_path)
            overlays.append(overlay)
            titles.append(f"true {true_label} / pred {pred_label} ({confidence:.2%})")
            logger.info("Saved %s", output_path)
    finally:
        gradcam.close()

    save_grid(overlays, titles, output_dir / "gradcam_examples.png")
    logger.info("Grad-CAM generation complete.")


if __name__ == "__main__":
    main()
