from __future__ import annotations

import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import h5py
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from src.prepare_svhn import find_svhn_split_dir
from src.utils import resolve_path


@dataclass(frozen=True)
class SequenceBox:
    label: int
    left: float
    top: float
    width: float
    height: float


@dataclass(frozen=True)
class SequenceRecord:
    image_path: str
    labels: list[int]
    boxes: list[SequenceBox]


def _decode_name(h5_file: h5py.File, ref: h5py.Reference) -> str:
    data = h5_file[ref][()]
    return "".join(chr(int(c)) for c in data.reshape(-1))


def _read_h5_values(h5_file: h5py.File, dataset: h5py.Dataset) -> list[float]:
    data = dataset[()]
    values: list[float] = []
    for item in data.reshape(-1):
        if isinstance(item, h5py.Reference):
            values.append(float(h5_file[item][()].reshape(-1)[0]))
        else:
            values.append(float(item))
    return values


def read_sequence_records(mat_path: Path, image_dir: Path) -> list[SequenceRecord]:
    records: list[SequenceRecord] = []
    with h5py.File(mat_path, "r") as h5_file:
        names = h5_file["digitStruct"]["name"][()].reshape(-1)
        boxes_refs = h5_file["digitStruct"]["bbox"][()].reshape(-1)
        for name_ref, box_ref in zip(names, boxes_refs):
            image_path = image_dir / _decode_name(h5_file, name_ref)
            if not image_path.exists():
                continue
            bbox_group = h5_file[box_ref]
            labels = _read_h5_values(h5_file, bbox_group["label"])
            lefts = _read_h5_values(h5_file, bbox_group["left"])
            tops = _read_h5_values(h5_file, bbox_group["top"])
            widths = _read_h5_values(h5_file, bbox_group["width"])
            heights = _read_h5_values(h5_file, bbox_group["height"])

            boxes: list[SequenceBox] = []
            for idx, raw_label in enumerate(labels):
                label = int(raw_label)
                if label == 10:
                    label = 0
                boxes.append(
                    SequenceBox(
                        label=label,
                        left=lefts[idx],
                        top=tops[idx],
                        width=widths[idx],
                        height=heights[idx],
                    )
                )
            boxes = sorted(boxes, key=lambda box: box.left)
            records.append(SequenceRecord(str(image_path), [box.label for box in boxes], boxes))
    return records


def _record_from_json(item: dict) -> SequenceRecord:
    return SequenceRecord(
        image_path=item["image_path"],
        labels=[int(v) for v in item["labels"]],
        boxes=[SequenceBox(**box) for box in item["boxes"]],
    )


def _write_records(path: Path, records: list[SequenceRecord]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = []
    for record in records:
        payload.append(
            {
                "image_path": record.image_path,
                "labels": record.labels,
                "boxes": [asdict(box) for box in record.boxes],
            }
        )
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _read_records(path: Path) -> list[SequenceRecord]:
    return [_record_from_json(item) for item in json.loads(path.read_text(encoding="utf-8"))]


def build_or_load_sequence_records(config: dict, force: bool = False) -> dict[str, list[SequenceRecord]]:
    processed_dir = resolve_path(config["paths"]["processed_dir"])
    cache_paths = {split: processed_dir / f"sequence_{split}.json" for split in ["train", "val", "test"]}
    if not force and all(path.exists() for path in cache_paths.values()):
        return {split: _read_records(path) for split, path in cache_paths.items()}

    raw_dir = resolve_path(config["paths"]["raw_dir"])
    extracted_dir = resolve_path(config["paths"]["extracted_dir"])
    train_dir = find_svhn_split_dir(raw_dir, extracted_dir, "train")
    test_dir = find_svhn_split_dir(raw_dir, extracted_dir, "test")

    train_records = read_sequence_records(train_dir / "digitStruct.mat", train_dir)
    test_records = read_sequence_records(test_dir / "digitStruct.mat", test_dir)

    rng = random.Random(int(config["project"]["seed"]))
    rng.shuffle(train_records)
    val_count = int(len(train_records) * float(config["data"]["val_ratio"]))
    records = {
        "val": train_records[:val_count],
        "train": train_records[val_count:],
        "test": test_records,
    }
    for split, split_records in records.items():
        _write_records(cache_paths[split], split_records)
    return records


def crop_sequence_region(image: Image.Image, boxes: list[SequenceBox], padding_ratio: float) -> Image.Image:
    image = image.convert("RGB")
    if not boxes:
        return image

    img_w, img_h = image.size
    left = min(box.left for box in boxes)
    top = min(box.top for box in boxes)
    right = max(box.left + box.width for box in boxes)
    bottom = max(box.top + box.height for box in boxes)
    pad_x = (right - left) * padding_ratio
    pad_y = (bottom - top) * padding_ratio

    crop_box = (
        max(0, int(round(left - pad_x))),
        max(0, int(round(top - pad_y))),
        min(img_w, int(round(right + pad_x))),
        min(img_h, int(round(bottom + pad_y))),
    )
    return image.crop(crop_box)


def crop_single_digit_region(image: Image.Image, box: SequenceBox, padding_ratio: float) -> Image.Image:
    image = image.convert("RGB")
    img_w, img_h = image.size
    pad_x = box.width * padding_ratio
    pad_y = box.height * padding_ratio
    crop_box = (
        max(0, int(round(box.left - pad_x))),
        max(0, int(round(box.top - pad_y))),
        min(img_w, int(round(box.left + box.width + pad_x))),
        min(img_h, int(round(box.top + box.height + pad_y))),
    )
    return image.crop(crop_box)


def letterbox_resize(image: Image.Image, size: int, fill: tuple[int, int, int] = (128, 128, 128)) -> Image.Image:
    image = image.convert("RGB")
    image.thumbnail((size, size), Image.Resampling.LANCZOS)
    canvas = Image.new("RGB", (size, size), fill)
    x = (size - image.width) // 2
    y = (size - image.height) // 2
    canvas.paste(image, (x, y))
    return canvas


def build_sequence_transform(config: dict, train: bool) -> transforms.Compose:
    mean = [float(v) for v in config["data"]["mean"]]
    std = [float(v) for v in config["data"]["std"]]
    ops: list = []
    if train:
        ops.extend(
            [
                transforms.RandomRotation(5),
                transforms.RandomAffine(degrees=0, translate=(0.03, 0.03)),
                transforms.ColorJitter(brightness=0.15, contrast=0.15),
            ]
        )
    ops.extend([transforms.ToTensor(), transforms.Normalize(mean=mean, std=std)])
    return transforms.Compose(ops)


class SVHNSequenceDataset(Dataset):
    def __init__(self, records: list[SequenceRecord], config: dict, train: bool = False):
        self.records = records
        self.image_size = int(config["sequence_model"]["image_size"])
        self.max_digits = int(config["sequence_model"]["max_digits"])
        self.use_bbox_crop = bool(config["sequence_model"].get("use_bbox_crop", False))
        self.padding_ratio = float(config["sequence_model"]["crop_padding_ratio"])
        self.transform = build_sequence_transform(config, train=train)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int):
        record = self.records[index]
        image = Image.open(record.image_path).convert("RGB")
        if self.use_bbox_crop:
            image = crop_sequence_region(image, record.boxes, self.padding_ratio)
        image = letterbox_resize(image, self.image_size)
        tensor = self.transform(image)

        labels = record.labels[: self.max_digits]
        length = min(len(record.labels), self.max_digits)
        digit_targets = torch.full((self.max_digits,), -100, dtype=torch.long)
        if labels:
            digit_targets[: len(labels)] = torch.tensor(labels, dtype=torch.long)
        return tensor, torch.tensor(length, dtype=torch.long), digit_targets, "".join(str(v) for v in labels)


def create_sequence_dataloaders(config: dict, force_annotations: bool = False) -> dict[str, DataLoader]:
    records = build_or_load_sequence_records(config, force=force_annotations)
    loaders: dict[str, DataLoader] = {}
    for split in ["train", "val", "test"]:
        dataset = SVHNSequenceDataset(records[split], config, train=(split == "train"))
        loaders[split] = DataLoader(
            dataset,
            batch_size=int(config["training"]["batch_size"] if split != "test" else config["evaluation"]["batch_size"]),
            shuffle=(split == "train"),
            num_workers=int(config["training"]["num_workers"] if split != "test" else config["evaluation"]["num_workers"]),
            pin_memory=torch.cuda.is_available(),
        )
    return loaders


def preprocess_sequence_image(image: Image.Image, config: dict) -> torch.Tensor:
    image_size = int(config["sequence_model"]["image_size"])
    image = letterbox_resize(image.convert("RGB"), image_size)
    transform = build_sequence_transform(config, train=False)
    return transform(image).unsqueeze(0)
