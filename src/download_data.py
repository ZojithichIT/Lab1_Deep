"""Download Fashion-MNIST CSV files from Kaggle using kagglehub."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import kagglehub

from src.config import DATA_DIR
from src.data_loader import load_fashion_mnist_csv

KAGGLE_DATASET: str = "zalando-research/fashionmnist"
REQUIRED_FILES: tuple[str, str] = (
    "fashion-mnist_train.csv",
    "fashion-mnist_test.csv",
)


def download_fashion_mnist_csv(
    data_dir: Path | str = DATA_DIR,
    force: bool = False,
) -> tuple[Path, Path]:
    """Download Fashion-MNIST CSVs from Kaggle into data_dir and verify them."""
    target_dir = Path(data_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    train_dest = target_dir / REQUIRED_FILES[0]
    test_dest = target_dir / REQUIRED_FILES[1]

    if train_dest.is_file() and test_dest.is_file() and not force:
        print(f"CSV files already exist in {target_dir}. Use --force to re-download.")
        return train_dest, test_dest

    print(f"Downloading Kaggle dataset: {KAGGLE_DATASET} ...")
    cached_path = Path(kagglehub.dataset_download(KAGGLE_DATASET))

    for filename in REQUIRED_FILES:
        src_file = cached_path / filename
        if not src_file.is_file():
            raise FileNotFoundError(
                f"Expected file '{filename}' not found in Kaggle cache: {cached_path}"
            )
        dest_file = target_dir / filename
        shutil.copy2(src_file, dest_file)
        print(f"Copied {filename} -> {dest_file}")

    load_fashion_mnist_csv(train_dest, verbose=True)
    load_fashion_mnist_csv(test_dest, verbose=True)
    return train_dest, test_dest


def main() -> None:
    """CLI entry point for downloading Fashion-MNIST CSVs from Kaggle."""
    parser = argparse.ArgumentParser(
        description="Download Fashion-MNIST CSV files from Kaggle via kagglehub."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA_DIR,
        help="Destination directory for the CSV files.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing CSV files if present.",
    )
    args = parser.parse_args()
    download_fashion_mnist_csv(data_dir=args.data_dir, force=args.force)


if __name__ == "__main__":
    main()
