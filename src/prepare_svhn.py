from __future__ import annotations

import argparse
import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import h5py
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from src.utils import class_names, configure_logging, ensure_dir, load_config, resolve_path, save_json, set_seed


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


@dataclass(frozen=True)
class DigitBox:
    label: int
    left: float
    top: float
    width: float
    height: float


@dataclass(frozen=True)
class DigitCropTask:
    image_path: Path
    source_split: str
    image_index: int
    digit_index: int
    box: DigitBox


def _decode_name(h5_file: h5py.File, ref: h5py.Reference) -> str:
    data = h5_file[ref][()]
    return "".join(chr(int(c)) for c in data.reshape(-1))


def _read_h5_values(h5_file: h5py.File, dataset: h5py.Dataset) -> list[float]:
    data = dataset[()]
    values: list[float] = []
    for item in data.reshape(-1):
        if isinstance(item, h5py.Reference):
            ref_data = h5_file[item][()]
            values.append(float(ref_data.reshape(-1)[0]))
        else:
            values.append(float(item))
    return values


def read_digit_struct(mat_path: Path, image_dir: Path, source_split: str) -> list[DigitCropTask]:
    tasks: list[DigitCropTask] = []
    with h5py.File(mat_path, "r") as h5_file:
        names = h5_file["digitStruct"]["name"]
        boxes = h5_file["digitStruct"]["bbox"]
        name_refs = names[()].reshape(-1)
        box_refs = boxes[()].reshape(-1)

        for image_index, (name_ref, box_ref) in enumerate(zip(name_refs, box_refs)):
            image_name = _decode_name(h5_file, name_ref)
            image_path = image_dir / image_name
            if not image_path.exists():
                continue

            bbox_group = h5_file[box_ref]
            labels = _read_h5_values(h5_file, bbox_group["label"])
            lefts = _read_h5_values(h5_file, bbox_group["left"])
            tops = _read_h5_values(h5_file, bbox_group["top"])
            widths = _read_h5_values(h5_file, bbox_group["width"])
            heights = _read_h5_values(h5_file, bbox_group["height"])

            for digit_index, raw_label in enumerate(labels):
                label = int(raw_label)
                if label == 10:
                    label = 0
                box = DigitBox(
                    label=label,
                    left=lefts[digit_index],
                    top=tops[digit_index],
                    width=widths[digit_index],
                    height=heights[digit_index],
                )
                tasks.append(
                    DigitCropTask(
                        image_path=image_path,
                        source_split=source_split,
                        image_index=image_index + 1,
                        digit_index=digit_index,
                        box=box,
                    )
                )
    return tasks


def find_svhn_split_dir(raw_dir: Path, extracted_dir: Path, split: str) -> Path:
    candidates = [
        raw_dir / split / split,
        raw_dir / split,
        extracted_dir / split,
        extracted_dir / split / split,
    ]
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Cannot find SVHN {split} directory. Tried: {candidates}")


def has_class_folders(path: Path) -> bool:
    return all((path / name).is_dir() for name in class_names())


def image_files(path: Path) -> Iterable[Path]:
    for item in path.rglob("*"):
        if item.is_file() and item.suffix.lower() in IMAGE_EXTENSIONS:
            yield item


def crop_and_save(task: DigitCropTask, output_root: Path, image_size: int, padding_ratio: float) -> bool:
    with Image.open(task.image_path) as image:
        image = image.convert("RGB")
        img_w, img_h = image.size
        box = task.box
        pad_w = box.width * padding_ratio
        pad_h = box.height * padding_ratio

        left = max(0, int(round(box.left - pad_w)))
        top = max(0, int(round(box.top - pad_h)))
        right = min(img_w, int(round(box.left + box.width + pad_w)))
        bottom = min(img_h, int(round(box.top + box.height + pad_h)))

        if right <= left or bottom <= top:
            return False

        cropped = image.crop((left, top, right, bottom)).resize((image_size, image_size), Image.Resampling.LANCZOS)
        class_dir = output_root / str(task.box.label)
        class_dir.mkdir(parents=True, exist_ok=True)
        output_name = f"{task.source_split}_{task.image_index:06d}_{task.digit_index:02d}_{task.box.label}.png"
        cropped.save(class_dir / output_name)
    return True


def copy_imagefolder_split(source_dir: Path, output_dir: Path, image_size: int) -> dict[str, int]:
    counts = {name: 0 for name in class_names()}
    for class_name in class_names():
        class_dir = source_dir / class_name
        target_dir = output_dir / class_name
        target_dir.mkdir(parents=True, exist_ok=True)
        for path in image_files(class_dir):
            with Image.open(path) as image:
                image = image.convert("RGB").resize((image_size, image_size), Image.Resampling.LANCZOS)
                image.save(target_dir / path.name)
            counts[class_name] += 1
    return counts


def count_processed(split_dir: Path) -> dict[str, int]:
    counts = {name: 0 for name in class_names()}
    for class_name in class_names():
        class_dir = split_dir / class_name
        if class_dir.exists():
            counts[class_name] = sum(1 for _ in image_files(class_dir))
    return counts


def split_has_images(split_dir: Path) -> bool:
    return sum(count_processed(split_dir).values()) > 0


def prepare_from_digit_struct(
    raw_dir: Path,
    extracted_dir: Path,
    processed_dir: Path,
    image_size: int,
    padding_ratio: float,
    val_ratio: float,
    seed: int,
    use_extra: bool,
    logger,
) -> dict[str, dict[str, int]]:
    train_dir = find_svhn_split_dir(raw_dir, extracted_dir, "train")
    test_dir = find_svhn_split_dir(raw_dir, extracted_dir, "test")

    train_mat = train_dir / "digitStruct.mat"
    test_mat = test_dir / "digitStruct.mat"
    if not train_mat.exists() or not test_mat.exists():
        raise FileNotFoundError("digitStruct.mat is required for SVHN raw image cropping.")

    logger.info("Reading train annotations from %s", train_mat)
    train_tasks = read_digit_struct(train_mat, train_dir, "train")
    rng = random.Random(seed)
    rng.shuffle(train_tasks)
    val_count = int(len(train_tasks) * val_ratio)
    val_tasks = train_tasks[:val_count]
    train_tasks = train_tasks[val_count:]

    test_tasks = read_digit_struct(test_mat, test_dir, "test")

    if use_extra:
        try:
            extra_dir = find_svhn_split_dir(raw_dir, extracted_dir, "extra")
            extra_mat = extra_dir / "digitStruct.mat"
            if extra_mat.exists():
                logger.info("Reading extra annotations from %s", extra_mat)
                train_tasks.extend(read_digit_struct(extra_mat, extra_dir, "extra"))
        except FileNotFoundError:
            logger.warning("use_extra is true, but no extra split was found.")

    split_tasks = {"train": train_tasks, "val": val_tasks, "test": test_tasks}
    for split, tasks in split_tasks.items():
        logger.info("Cropping %s digits for %s split", len(tasks), split)
        for task in tasks:
            crop_and_save(task, processed_dir / split, image_size, padding_ratio)

    return {split: count_processed(processed_dir / split) for split in split_tasks}


def prepare_from_class_folders(
    raw_dir: Path,
    processed_dir: Path,
    image_size: int,
    val_ratio: float,
    seed: int,
    logger,
) -> dict[str, dict[str, int]]:
    train_source = raw_dir / "train"
    test_source = raw_dir / "test"
    if not has_class_folders(train_source) or not has_class_folders(test_source):
        raise FileNotFoundError("No digitStruct.mat and no 0-9 class folders were found.")

    rng = random.Random(seed)
    for class_name in class_names():
        images = list(image_files(train_source / class_name))
        rng.shuffle(images)
        val_count = int(len(images) * val_ratio)
        for split, paths in {"val": images[:val_count], "train": images[val_count:]}.items():
            target_dir = processed_dir / split / class_name
            target_dir.mkdir(parents=True, exist_ok=True)
            for path in paths:
                with Image.open(path) as image:
                    image = image.convert("RGB").resize((image_size, image_size), Image.Resampling.LANCZOS)
                    image.save(target_dir / path.name)

    logger.info("Copying test class folders.")
    copy_imagefolder_split(test_source, processed_dir / "test", image_size)
    return {split: count_processed(processed_dir / split) for split in ["train", "val", "test"]}


def plot_class_distribution(counts: dict[str, dict[str, int]], output_path: Path) -> None:
    labels = class_names()
    x = np.arange(len(labels))
    width = 0.25

    plt.figure(figsize=(10, 5))
    for idx, split in enumerate(["train", "val", "test"]):
        values = [counts.get(split, {}).get(label, 0) for label in labels]
        plt.bar(x + (idx - 1) * width, values, width=width, label=split)
    plt.xticks(x, labels)
    plt.xlabel("Digit class")
    plt.ylabel("Number of samples")
    plt.title("Processed SVHN class distribution")
    plt.legend()
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def plot_sample_grid(processed_dir: Path, output_path: Path, max_per_class: int = 5) -> None:
    samples: list[tuple[str, Path]] = []
    for class_name in class_names():
        class_paths = list(image_files(processed_dir / "train" / class_name))[:max_per_class]
        samples.extend((class_name, path) for path in class_paths)

    if not samples:
        return

    rows = 10
    cols = max_per_class
    plt.figure(figsize=(cols * 1.4, rows * 1.4))
    for idx, (class_name, path) in enumerate(samples[: rows * cols]):
        ax = plt.subplot(rows, cols, idx + 1)
        with Image.open(path) as image:
            ax.imshow(image.convert("RGB"))
        ax.set_title(class_name, fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare SVHN data into ImageFolder format.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--force", action="store_true", help="Remove existing processed data before preparing.")
    args = parser.parse_args()

    config = load_config(args.config)
    seed = int(config["project"]["seed"])
    set_seed(seed)

    logger = configure_logging("outputs/logs", "prepare_svhn")
    raw_dir = resolve_path(config["paths"]["raw_dir"])
    extracted_dir = resolve_path(config["paths"]["extracted_dir"])
    processed_dir = resolve_path(config["paths"]["processed_dir"])
    figures_dir = ensure_dir(Path(config["paths"]["outputs_dir"]) / "figures")

    if args.force and processed_dir.exists():
        logger.info("Removing existing processed directory: %s", processed_dir)
        shutil.rmtree(processed_dir)

    if any(split_has_images(processed_dir / split) for split in ["train", "val", "test"]):
        logger.info("Processed data already exists. Use --force to rebuild.")
        counts = {split: count_processed(processed_dir / split) for split in ["train", "val", "test"]}
    else:
        for split in ["train", "val", "test"]:
            for class_name in class_names():
                (processed_dir / split / class_name).mkdir(parents=True, exist_ok=True)

        try:
            counts = prepare_from_digit_struct(
                raw_dir=raw_dir,
                extracted_dir=extracted_dir,
                processed_dir=processed_dir,
                image_size=int(config["data"]["image_size"]),
                padding_ratio=float(config["data"]["padding_ratio"]),
                val_ratio=float(config["data"]["val_ratio"]),
                seed=seed,
                use_extra=bool(config["data"]["use_extra"]),
                logger=logger,
            )
        except FileNotFoundError:
            logger.info("Falling back to class-folder data preparation.")
            counts = prepare_from_class_folders(
                raw_dir=raw_dir,
                processed_dir=processed_dir,
                image_size=int(config["data"]["image_size"]),
                val_ratio=float(config["data"]["val_ratio"]),
                seed=seed,
                logger=logger,
            )

    save_json(counts, Path(config["paths"]["outputs_dir"]) / "logs" / "processed_counts.json")
    plot_class_distribution(counts, figures_dir / "class_distribution.png")
    plot_sample_grid(processed_dir, figures_dir / "sample_digits.png")
    logger.info("Done. Counts: %s", counts)


if __name__ == "__main__":
    main()
