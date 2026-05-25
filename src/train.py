from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from tqdm import tqdm

from src.dataset import create_dataloaders
from src.model import build_model, save_checkpoint
from src.utils import configure_logging, get_device, load_config, save_json, set_seed, write_csv


def accuracy_from_logits(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = logits.argmax(dim=1)
    return (preds == targets).float().mean().item()


def run_epoch(model, loader, criterion, device, optimizer=None, desc: str = "") -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    total_correct = 0
    total_count = 0

    with torch.set_grad_enabled(is_train):
        for images, targets in tqdm(loader, desc=desc, leave=False):
            images = images.to(device)
            targets = targets.to(device)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            logits = model(images)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            total_correct += (logits.argmax(dim=1) == targets).sum().item()
            total_count += batch_size

    return total_loss / max(total_count, 1), total_correct / max(total_count, 1)


def build_optimizer(model: nn.Module, config: dict):
    optimizer_name = str(config["training"]["optimizer"]).lower()
    lr = float(config["training"]["learning_rate"])
    weight_decay = float(config["training"]["weight_decay"])
    if optimizer_name == "sgd":
        return optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    if optimizer_name == "adam":
        return optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def plot_history(history: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, [row["train_loss"] for row in history], label="train")
    plt.plot(epochs, [row["val_loss"] for row in history], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss curve")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, [row["train_acc"] for row in history], label="train")
    plt.plot(epochs, [row["val_acc"] for row in history], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy curve")
    plt.legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train SimpleCNN on processed SVHN digits.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--fast-dev-run", action="store_true", help="Run two short epochs for smoke testing.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs
    if args.fast_dev_run:
        config["training"]["epochs"] = 2

    set_seed(int(config["project"]["seed"]))
    logger = configure_logging("outputs/logs", "train")
    device = get_device()
    logger.info("Using device: %s", device)

    loaders = create_dataloaders(config, train=True)
    model = build_model(num_classes=10, config=config).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, config)

    best_val_acc = 0.0
    best_epoch = 0
    epochs_without_improvement = 0
    patience = int(config["training"]["early_stopping_patience"])
    history: list[dict] = []
    start_time = time.time()

    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        train_loss, train_acc = run_epoch(model, loaders["train"], criterion, device, optimizer, desc=f"train {epoch}")
        val_loss, val_acc = run_epoch(model, loaders["val"], criterion, device, optimizer=None, desc=f"val {epoch}")

        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_acc": train_acc,
            "val_loss": val_loss,
            "val_acc": val_acc,
            "elapsed_seconds": round(time.time() - start_time, 2),
        }
        history.append(row)
        logger.info(
            "Epoch %03d | train_loss %.4f | train_acc %.4f | val_loss %.4f | val_acc %.4f",
            epoch,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            epochs_without_improvement = 0
            save_checkpoint(
                model=model,
                path=config["paths"]["model_path"],
                epoch=epoch,
                best_val_acc=best_val_acc,
                config=config,
                class_to_idx=loaders["train"].dataset.class_to_idx,
            )
            logger.info("Saved best model with val_acc %.4f", best_val_acc)
        else:
            epochs_without_improvement += 1

        if epochs_without_improvement >= patience:
            logger.info("Early stopping after %s epochs without improvement.", patience)
            break

    write_csv(history, config["paths"]["history_path"])
    plot_history(history, Path(config["paths"]["outputs_dir"]) / "figures" / "training_curve.png")
    save_json(
        {"best_epoch": best_epoch, "best_val_acc": best_val_acc, "history": history},
        Path(config["paths"]["outputs_dir"]) / "logs" / "training_summary.json",
    )
    logger.info("Training complete. Best epoch: %s, best val_acc: %.4f", best_epoch, best_val_acc)


if __name__ == "__main__":
    main()
