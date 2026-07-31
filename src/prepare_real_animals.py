from __future__ import annotations

import argparse
import shutil
import urllib.request
import zipfile
from pathlib import Path

from src.config import DATA_DIR, REAL_DATA_DIR


DATASET_URL = "https://storage.googleapis.com/tensorflow-1-public/course2/cats_and_dogs_filtered.zip"
ARCHIVE_PATH = DATA_DIR / "raw" / "cats_and_dogs_filtered.zip"
EXTRACT_DIR = DATA_DIR / "raw" / "cats_and_dogs_filtered"
SOURCE_ROOT = EXTRACT_DIR / "cats_and_dogs_filtered"
CLASSES = ["cats", "dogs"]


def download_archive() -> None:
    ARCHIVE_PATH.parent.mkdir(parents=True, exist_ok=True)
    if ARCHIVE_PATH.exists() and ARCHIVE_PATH.stat().st_size > 0:
        return
    print("Descargando dataset real de gatos y perros...")
    urllib.request.urlretrieve(DATASET_URL, ARCHIVE_PATH)


def extract_archive() -> None:
    if SOURCE_ROOT.exists():
        return
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    print("Extrayendo imagenes reales...")
    with zipfile.ZipFile(ARCHIVE_PATH, "r") as zip_ref:
        zip_ref.extractall(EXTRACT_DIR)


def copy_images(source_dir: Path, target_dir: Path, limit: int, start_index: int) -> int:
    target_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    for image_path in sorted(source_dir.glob("*.jpg")):
        if limit > 0 and copied >= limit:
            break
        target_path = target_dir / f"{source_dir.name}_{start_index + copied:04d}.jpg"
        if not target_path.exists():
            shutil.copy2(image_path, target_path)
        copied += 1
    return copied


def prepare_real_animals(output_dir: Path = REAL_DATA_DIR, max_per_class: int = 1000) -> Path:
    existing_classes = [path for path in output_dir.glob("*") if path.is_dir()]
    if existing_classes and all(any(path.glob("*.jpg")) for path in existing_classes):
        return output_dir

    download_archive()
    extract_archive()
    output_dir.mkdir(parents=True, exist_ok=True)

    for class_name in CLASSES:
        target_dir = output_dir / class_name
        train_dir = SOURCE_ROOT / "train" / class_name
        validation_dir = SOURCE_ROOT / "validation" / class_name
        per_split = max_per_class // 2 if max_per_class > 0 else 0
        copied_train = copy_images(train_dir, target_dir, per_split, 0)
        copy_images(validation_dir, target_dir, max_per_class - copied_train if max_per_class > 0 else 0, copied_train)

    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepara un dataset real de gatos y perros.")
    parser.add_argument("--output-dir", type=Path, default=REAL_DATA_DIR)
    parser.add_argument("--max-per-class", type=int, default=1000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = prepare_real_animals(args.output_dir, args.max_per_class)
    print(f"Dataset real listo en: {output_dir}")


if __name__ == "__main__":
    main()
