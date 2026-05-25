from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from tqdm import tqdm

from src.dataset import create_dataloaders
from src.model import load_model_from_checkpoint
from src.utils import class_names, configure_logging, get_device, load_config, save_json


def collect_predictions(model, loader, device) -> tuple[np.ndarray, np.ndarray]:
    all_targets: list[int] = []
    all_preds: list[int] = []
    model.eval()
    with torch.no_grad():
        for images, targets in tqdm(loader, desc="evaluate", leave=False):
            images = images.to(device)
            logits = model(images)
            preds = logits.argmax(dim=1).cpu().numpy().tolist()
            all_preds.extend(preds)
            all_targets.extend(targets.numpy().tolist())
    return np.array(all_targets), np.array(all_preds)


def plot_confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, output_path: Path) -> None:
    cm = confusion_matrix(y_true, y_pred, labels=list(range(10)))
    plt.figure(figsize=(8, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names(), yticklabels=class_names())
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.title("SVHN confusion matrix")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the trained CNN on the SVHN test split.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    logger = configure_logging("outputs/logs", "evaluate")
    device = get_device()
    model_path = args.model or config["paths"]["model_path"]
    model, checkpoint = load_model_from_checkpoint(model_path, device=device)
    loaders = create_dataloaders(config, train=False)

    y_true, y_pred = collect_predictions(model, loaders["test"], device)
    acc = accuracy_score(y_true, y_pred)
    report = classification_report(
        y_true,
        y_pred,
        labels=list(range(10)),
        target_names=class_names(),
        digits=4,
        zero_division=0,
    )

    logs_dir = Path(config["paths"]["outputs_dir"]) / "logs"
    figures_dir = Path(config["paths"]["outputs_dir"]) / "figures"
    save_json(
        {
            "test_accuracy": float(acc),
            "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
            "checkpoint_best_val_acc": float(checkpoint.get("best_val_acc", 0.0)),
        },
        logs_dir / "evaluation_metrics.json",
    )
    report_path = logs_dir / "classification_report.txt"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report, encoding="utf-8")
    plot_confusion_matrix(y_true, y_pred, figures_dir / "confusion_matrix.png")
    logger.info("Test accuracy: %.4f", acc)
    logger.info("Classification report saved to %s", report_path)


if __name__ == "__main__":
    main()
