from __future__ import annotations

import argparse
import tarfile
import urllib.request
from pathlib import Path

from src.utils import ensure_dir, load_config, resolve_path


URLS = {
    "train": "http://ufldl.stanford.edu/housenumbers/train.tar.gz",
    "test": "http://ufldl.stanford.edu/housenumbers/test.tar.gz",
    "extra": "http://ufldl.stanford.edu/housenumbers/extra.tar.gz",
}


def download_file(url: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    if output_path.exists():
        print(f"Skip existing file: {output_path}")
        return
    print(f"Downloading {url}")
    urllib.request.urlretrieve(url, output_path)
    print(f"Saved to {output_path}")


def extract_archive(archive_path: Path, extracted_dir: Path) -> None:
    target_dir = extracted_dir / archive_path.name.replace(".tar.gz", "")
    if target_dir.exists() and any(target_dir.iterdir()):
        print(f"Skip existing extracted directory: {target_dir}")
        return
    print(f"Extracting {archive_path} -> {extracted_dir}")
    extracted_dir.mkdir(parents=True, exist_ok=True)
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(extracted_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description="Download SVHN archives.")
    parser.add_argument("--config", default="configs/default.yaml")
    parser.add_argument("--include-extra", action="store_true")
    parser.add_argument("--extract", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    raw_dir = ensure_dir(config["paths"]["raw_dir"])
    extracted_dir = ensure_dir(config["paths"]["extracted_dir"])

    splits = ["train", "test"]
    if args.include_extra:
        splits.append("extra")

    for split in splits:
        archive_path = raw_dir / f"{split}.tar.gz"
        download_file(URLS[split], archive_path)
        if args.extract:
            extract_archive(resolve_path(archive_path), extracted_dir)


if __name__ == "__main__":
    main()
