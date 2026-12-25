"""Convert Fashion-MNIST raw IDX (ubyte / ubyte.gz) files into CSV files.

This script downloads the official Fashion-MNIST IDX archives if they are
missing (unless ``--no-download`` is passed), verifies MD5 checksums, and
writes ``fashion-mnist_train.csv`` and ``fashion-mnist_test.csv`` with header
``label,pixel1,...,pixel784`` compatible with ``src/data_loader.py``.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import struct
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, IMAGE_HEIGHT, IMAGE_WIDTH, NUM_FEATURES

MIRRORS: tuple[str, ...] = (
    "https://github.com/zalandoresearch/fashion-mnist/raw/master/data/fashion/",
    "http://fashion-mnist.s3-website.eu-central-1.amazonaws.com/",
)

EXPECTED_MD5: dict[str, str] = {
    "train-images-idx3-ubyte.gz": "8d4fb7e6c68d591d4c3dfef9ec88bf0d",
    "train-labels-idx1-ubyte.gz": "25c81989df183df01b3e8a0aad5dffbe",
    "t10k-images-idx3-ubyte.gz": "bef4ecab320f06d8554ea6380940ec79",
    "t10k-labels-idx1-ubyte.gz": "bb300cfdad3c16e7a12a480ee83cd310",
}

SPLITS: dict[str, tuple[str, str, str]] = {
    "train": (
        "train-images-idx3-ubyte",
        "train-labels-idx1-ubyte",
        "fashion-mnist_train.csv",
    ),
    "test": (
        "t10k-images-idx3-ubyte",
        "t10k-labels-idx1-ubyte",
        "fashion-mnist_test.csv",
    ),
}


def _compute_md5(file_path: Path) -> str:
    """Compute the hexadecimal MD5 digest of a file."""
    digest = hashlib.md5()
    with file_path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_raw_files(raw_dir: Path, allow_download: bool = True) -> None:
    """Ensure all four Fashion-MNIST IDX files are present in ``raw_dir``."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    for gz_name, expected_hash in EXPECTED_MD5.items():
        raw_name = gz_name[:-3]
        raw_path = raw_dir / raw_name
        gz_path = raw_dir / gz_name

        if raw_path.is_file() and raw_path.stat().st_size > 0:
            continue

        if not gz_path.is_file() or gz_path.stat().st_size == 0:
            if not allow_download:
                raise FileNotFoundError(
                    f"Missing raw Fashion-MNIST file: {raw_path} (and {gz_path}). "
                    "Re-run without --no-download to fetch official files."
                )
            last_error: Exception | None = None
            for base_url in MIRRORS:
                url = base_url + gz_name
                try:
                    print(f"Downloading {url} -> {gz_path}")
                    urllib.request.urlretrieve(url, gz_path)
                    last_error = None
                    break
                except Exception as exc:  # pragma: no cover - network fallback
                    last_error = exc
                    print(f"Download failed from {url}: {exc}")
            if last_error is not None:
                raise RuntimeError(f"Unable to download {gz_name}") from last_error

        actual_hash = _compute_md5(gz_path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"MD5 mismatch for {gz_path}: got {actual_hash}, expected {expected_hash}"
            )


def _open_idx_file(raw_dir: Path, filename: str):
    """Open either an uncompressed IDX file or its ``.gz`` counterpart."""
    raw_path = raw_dir / filename
    if raw_path.is_file():
        return raw_path.open("rb")
    gz_path = raw_dir / f"{filename}.gz"
    if gz_path.is_file():
        return gzip.open(gz_path, "rb")
    raise FileNotFoundError(f"Missing IDX file: {raw_path} (or {gz_path})")


def read_idx_images(raw_dir: Path, filename: str) -> np.ndarray:
    """Read an IDX3 image file into a uint8 array of shape ``(N, 784)``."""
    with _open_idx_file(raw_dir, filename) as handle:
        magic, count, rows, cols = struct.unpack(">IIII", handle.read(16))
        if magic != 2051:
            raise ValueError(f"Invalid IDX3 magic number {magic} in {filename}")
        if rows != IMAGE_HEIGHT or cols != IMAGE_WIDTH:
            raise ValueError(
                f"Expected {IMAGE_HEIGHT}x{IMAGE_WIDTH} images, got {rows}x{cols}"
            )
        pixels = np.frombuffer(handle.read(), dtype=np.uint8)
        expected_size = count * NUM_FEATURES
        if pixels.size != expected_size:
            raise ValueError(
                f"Expected {expected_size} pixel bytes in {filename}, got {pixels.size}"
            )
        return pixels.reshape(count, NUM_FEATURES)


def read_idx_labels(raw_dir: Path, filename: str) -> np.ndarray:
    """Read an IDX1 label file into a uint8 array of shape ``(N,)``."""
    with _open_idx_file(raw_dir, filename) as handle:
        magic, count = struct.unpack(">II", handle.read(8))
        if magic != 2049:
            raise ValueError(f"Invalid IDX1 magic number {magic} in {filename}")
        labels = np.frombuffer(handle.read(), dtype=np.uint8)
        if labels.size != count:
            raise ValueError(
                f"Expected {count} label bytes in {filename}, got {labels.size}"
            )
        return labels


def convert_split_to_csv(
    raw_dir: Path,
    images_file: str,
    labels_file: str,
    output_csv: Path,
    force: bool = False,
) -> Path:
    """Convert one Fashion-MNIST split from IDX files to a CSV file."""
    if output_csv.is_file() and not force:
        print(f"Skipping existing file (use --force to overwrite): {output_csv}")
        return output_csv

    images = read_idx_images(raw_dir, images_file)
    labels = read_idx_labels(raw_dir, labels_file)
    if images.shape[0] != labels.shape[0]:
        raise ValueError(
            f"Image count ({images.shape[0]}) != label count ({labels.shape[0]})"
        )

    columns = ["label", *(f"pixel{i}" for i in range(1, NUM_FEATURES + 1))]
    data = np.column_stack((labels, images))
    df = pd.DataFrame(data, columns=columns)

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(output_csv, index=False)
    print(f"Wrote {output_csv} ({df.shape[0]} rows, {df.shape[1]} columns)")
    return output_csv


def convert_all(
    raw_dir: Path = DATA_DIR / "FashionMNIST" / "raw",
    output_dir: Path = DATA_DIR,
    allow_download: bool = True,
    force: bool = False,
) -> dict[str, Path]:
    """Ensure raw IDX files exist and convert both train and test splits to CSV."""
    ensure_raw_files(raw_dir=raw_dir, allow_download=allow_download)
    written: dict[str, Path] = {}
    for split_name, (img_file, lbl_file, csv_name) in SPLITS.items():
        written[split_name] = convert_split_to_csv(
            raw_dir=raw_dir,
            images_file=img_file,
            labels_file=lbl_file,
            output_csv=output_dir / csv_name,
            force=force,
        )
    return written


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Convert Fashion-MNIST raw IDX files to CSV format."
    )
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=DATA_DIR / "FashionMNIST" / "raw",
        help="Directory containing Fashion-MNIST raw IDX (.ubyte / .gz) files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory where fashion-mnist_train.csv and fashion-mnist_test.csv are written.",
    )
    parser.add_argument(
        "--no-download",
        action="store_true",
        help="Fail instead of downloading raw files if they are missing.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite existing CSV files if they already exist.",
    )
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""
    args = parse_args()
    convert_all(
        raw_dir=args.raw_dir,
        output_dir=args.output_dir,
        allow_download=not args.no_download,
        force=args.force,
    )


if __name__ == "__main__":
    main()
