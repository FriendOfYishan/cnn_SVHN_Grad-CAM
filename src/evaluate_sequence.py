from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch
from tqdm import tqdm

from src.sequence_dataset import create_sequence_dataloaders
from src.sequence_model import decode_sequence, load_sequence_model_from_checkpoint
from src.train_sequence import sequence_metrics
from src.utils import configure_logging, get_device, load_config, save_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the full sequence model.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    logger = configure_logging("outputs/logs", "evaluate_sequence")
    device = get_device()
    model_path = args.model or config["paths"]["sequence_model_path"]
    model, checkpoint = load_sequence_model_from_checkpoint(model_path, device=device)
    loaders = create_sequence_dataloaders(config)

    totals = Counter()
    examples: list[dict] = []
    model.eval()
    with torch.no_grad():
        for images, lengths, digit_targets, true_strings in tqdm(loaders["test"], desc="seq evaluate", leave=False):
            images = images.to(device)
            lengths = lengths.to(device)
            digit_targets = digit_targets.to(device)
            outputs = model(images)
            pred_strings, confidences = decode_sequence(outputs)
            metrics = sequence_metrics(outputs, lengths, digit_targets, list(true_strings))
            batch_size = images.size(0)
            totals["count"] += batch_size
            for key, value in metrics.items():
                totals[key] += value * batch_size
            if len(examples) < 30:
                for pred, true, conf in zip(pred_strings, true_strings, confidences):
                    examples.append({"true": true, "pred": pred, "confidence": round(conf, 4), "correct": pred == true})
                    if len(examples) >= 30:
                        break

    count = max(totals["count"], 1)
    metrics = {
        "test_exact_acc": totals["exact_acc"] / count,
        "test_length_acc": totals["length_acc"] / count,
        "test_digit_acc": totals["digit_acc"] / count,
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_best_val_exact_acc": float(checkpoint.get("best_exact_acc", 0.0)),
        "examples": examples,
    }
    save_json(metrics, Path(config["paths"]["outputs_dir"]) / "logs" / "sequence_evaluation_metrics.json")
    logger.info(
        "Sequence test exact_acc %.4f | length_acc %.4f | digit_acc %.4f",
        metrics["test_exact_acc"],
        metrics["test_length_acc"],
        metrics["test_digit_acc"],
    )


if __name__ == "__main__":
    main()
