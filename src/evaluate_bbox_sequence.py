from __future__ import annotations

import argparse
from pathlib import Path

import torch
from tqdm import tqdm

from src.dataset import single_image_tensor
from src.model import load_model_from_checkpoint
from src.sequence_dataset import build_or_load_sequence_records, crop_single_digit_region
from src.utils import configure_logging, get_device, load_config, save_json


def predict_record(model, record, config: dict, device: torch.device) -> tuple[str, float]:
    from PIL import Image

    image = Image.open(record.image_path).convert("RGB")
    image_size = int(config["data"]["image_size"])
    mean = [float(v) for v in config["data"]["mean"]]
    std = [float(v) for v in config["data"]["std"]]
    padding_ratio = float(config["data"].get("padding_ratio", 0.08))
    digits: list[str] = []
    confidences: list[float] = []
    for box in record.boxes:
        crop = crop_single_digit_region(image, box, padding_ratio)
        tensor = single_image_tensor(crop, image_size, mean, std).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1)[0]
            pred = int(probs.argmax().item())
        digits.append(str(pred))
        confidences.append(float(probs[pred].item()))
    return "".join(digits), sum(confidences) / max(len(confidences), 1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate SVHN sequence recognition using digitStruct boxes + digit CNN.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--model", default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    logger = configure_logging("outputs/logs", "evaluate_bbox_sequence")
    device = get_device()
    model, checkpoint = load_model_from_checkpoint(args.model or config["paths"]["model_path"], device=device)
    records = build_or_load_sequence_records(config)["test"]

    exact = 0
    digit_correct = 0
    digit_total = 0
    examples: list[dict] = []
    for record in tqdm(records, desc="bbox sequence evaluate", leave=False):
        pred, confidence = predict_record(model, record, config, device)
        true = "".join(str(v) for v in record.labels)
        exact += int(pred == true)
        digit_total += max(len(true), len(pred))
        for t, p in zip(true, pred):
            digit_correct += int(t == p)
        if len(examples) < 30:
            examples.append({"true": true, "pred": pred, "confidence": round(confidence, 4), "correct": pred == true})

    metrics = {
        "test_exact_acc": exact / max(len(records), 1),
        "test_digit_acc": digit_correct / max(digit_total, 1),
        "sample_count": len(records),
        "checkpoint_epoch": int(checkpoint.get("epoch", -1)),
        "checkpoint_best_val_acc": float(checkpoint.get("best_val_acc", 0.0)),
        "method": "digitStruct bounding boxes + single digit CNN",
        "examples": examples,
    }
    save_json(metrics, Path(config["paths"]["outputs_dir"]) / "logs" / "bbox_sequence_evaluation_metrics.json")
    logger.info(
        "BBox sequence exact_acc %.4f | digit_acc %.4f",
        metrics["test_exact_acc"],
        metrics["test_digit_acc"],
    )


if __name__ == "__main__":
    main()
