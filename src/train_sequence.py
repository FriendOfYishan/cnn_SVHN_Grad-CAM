from __future__ import annotations

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn, optim
from tqdm import tqdm

from src.sequence_dataset import create_sequence_dataloaders
from src.sequence_model import build_sequence_model, decode_sequence, save_sequence_checkpoint
from src.utils import configure_logging, get_device, load_config, save_json, set_seed, write_csv


def sequence_loss(outputs: dict, lengths: torch.Tensor, digit_targets: torch.Tensor, config: dict) -> torch.Tensor:
    length_weight = float(config["sequence_model"].get("length_loss_weight", 1.0))
    digit_weight = float(config["sequence_model"].get("digit_loss_weight", 1.0))
    ce = nn.CrossEntropyLoss()
    digit_ce = nn.CrossEntropyLoss(ignore_index=-100)

    loss = length_weight * ce(outputs["length_logits"], lengths)
    digit_logits: list[torch.Tensor] = outputs["digit_logits"]
    digit_loss = torch.zeros((), device=lengths.device)
    valid_positions = 0
    for pos, logits in enumerate(digit_logits):
        if (digit_targets[:, pos] != -100).any():
            digit_loss = digit_loss + digit_ce(logits, digit_targets[:, pos])
            valid_positions += 1
    digit_loss = digit_loss / max(valid_positions, 1)
    return loss + digit_weight * digit_loss


def sequence_metrics(outputs: dict, lengths: torch.Tensor, digit_targets: torch.Tensor, true_strings: list[str]) -> dict[str, float]:
    pred_strings, _confidences = decode_sequence(outputs)
    exact = sum(pred == true for pred, true in zip(pred_strings, true_strings))

    length_preds = outputs["length_logits"].argmax(dim=1)
    length_correct = (length_preds == lengths).sum().item()

    digit_logits: list[torch.Tensor] = outputs["digit_logits"]
    digit_correct = 0
    digit_total = 0
    for pos, logits in enumerate(digit_logits):
        mask = digit_targets[:, pos] != -100
        if mask.any():
            preds = logits.argmax(dim=1)
            digit_correct += (preds[mask] == digit_targets[:, pos][mask]).sum().item()
            digit_total += mask.sum().item()

    total = max(len(true_strings), 1)
    return {
        "exact_acc": exact / total,
        "length_acc": length_correct / total,
        "digit_acc": digit_correct / max(digit_total, 1),
    }


def run_epoch(model, loader, device, config, optimizer=None, desc: str = "") -> dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)
    totals = {"loss": 0.0, "exact_acc": 0.0, "length_acc": 0.0, "digit_acc": 0.0}
    count = 0

    with torch.set_grad_enabled(is_train):
        for images, lengths, digit_targets, true_strings in tqdm(loader, desc=desc, leave=False):
            images = images.to(device)
            lengths = lengths.to(device)
            digit_targets = digit_targets.to(device)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = sequence_loss(outputs, lengths, digit_targets, config)
            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = images.size(0)
            metrics = sequence_metrics(
                {key: value.detach() if torch.is_tensor(value) else [item.detach() for item in value] for key, value in outputs.items()},
                lengths.detach(),
                digit_targets.detach(),
                list(true_strings),
            )
            totals["loss"] += loss.item() * batch_size
            for key in ["exact_acc", "length_acc", "digit_acc"]:
                totals[key] += metrics[key] * batch_size
            count += batch_size

    return {key: value / max(count, 1) for key, value in totals.items()}


def build_optimizer(model, config: dict):
    return optim.Adam(
        model.parameters(),
        lr=float(config["training"]["learning_rate"]),
        weight_decay=float(config["training"]["weight_decay"]),
    )


def plot_sequence_history(history: list[dict], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [row["epoch"] for row in history]
    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(epochs, [row["train_loss"] for row in history], label="train")
    plt.plot(epochs, [row["val_loss"] for row in history], label="val")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Sequence loss")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, [row["train_exact_acc"] for row in history], label="train exact")
    plt.plot(epochs, [row["val_exact_acc"] for row in history], label="val exact")
    plt.plot(epochs, [row["val_digit_acc"] for row in history], label="val digit")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Sequence accuracy")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a full house-number sequence CNN.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--force-annotations", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.epochs is not None:
        config["training"]["epochs"] = args.epochs

    set_seed(int(config["project"]["seed"]))
    logger = configure_logging("outputs/logs", "train_sequence")
    device = get_device()
    logger.info("Using device: %s", device)

    loaders = create_sequence_dataloaders(config, force_annotations=args.force_annotations)
    model = build_sequence_model(config).to(device)
    if args.resume and Path(config["paths"]["sequence_model_path"]).exists():
        checkpoint = torch.load(config["paths"]["sequence_model_path"], map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        logger.info("Resumed sequence model from %s", config["paths"]["sequence_model_path"])
    optimizer = build_optimizer(model, config)

    best_exact_acc = 0.0
    best_epoch = 0
    no_improve = 0
    patience = int(config["training"]["early_stopping_patience"])
    history: list[dict] = []
    start_time = time.time()

    for epoch in range(1, int(config["training"]["epochs"]) + 1):
        train_metrics = run_epoch(model, loaders["train"], device, config, optimizer=optimizer, desc=f"seq train {epoch}")
        val_metrics = run_epoch(model, loaders["val"], device, config, optimizer=None, desc=f"seq val {epoch}")
        row = {
            "epoch": epoch,
            "train_loss": train_metrics["loss"],
            "train_exact_acc": train_metrics["exact_acc"],
            "train_length_acc": train_metrics["length_acc"],
            "train_digit_acc": train_metrics["digit_acc"],
            "val_loss": val_metrics["loss"],
            "val_exact_acc": val_metrics["exact_acc"],
            "val_length_acc": val_metrics["length_acc"],
            "val_digit_acc": val_metrics["digit_acc"],
            "elapsed_seconds": round(time.time() - start_time, 2),
        }
        history.append(row)
        logger.info(
            "Epoch %03d | train_exact %.4f | val_exact %.4f | val_length %.4f | val_digit %.4f | val_loss %.4f",
            epoch,
            row["train_exact_acc"],
            row["val_exact_acc"],
            row["val_length_acc"],
            row["val_digit_acc"],
            row["val_loss"],
        )

        if row["val_exact_acc"] > best_exact_acc:
            best_exact_acc = row["val_exact_acc"]
            best_epoch = epoch
            no_improve = 0
            save_sequence_checkpoint(
                model,
                config["paths"]["sequence_model_path"],
                epoch=epoch,
                best_exact_acc=best_exact_acc,
                config=config,
            )
            logger.info("Saved best sequence model with exact_acc %.4f", best_exact_acc)
        else:
            no_improve += 1
            if no_improve >= patience:
                logger.info("Early stopping after %s epochs without improvement.", patience)
                break

    output_dir = Path(config["paths"]["outputs_dir"])
    write_csv(history, output_dir / "logs" / "sequence_training_history.csv")
    plot_sequence_history(history, output_dir / "figures" / "sequence_training_curve.png")
    save_json(
        {"best_epoch": best_epoch, "best_val_exact_acc": best_exact_acc, "history": history},
        output_dir / "logs" / "sequence_training_summary.json",
    )
    logger.info("Sequence training complete. Best epoch: %s, best val exact acc: %.4f", best_epoch, best_exact_acc)


if __name__ == "__main__":
    main()
