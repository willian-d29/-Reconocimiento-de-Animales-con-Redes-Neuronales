from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

from src.config import DEMO_DATA_DIR


CIFAR10_CLASSES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]
ANIMAL_CLASSES = {"bird", "cat", "deer", "dog", "frog", "horse"}


def prepare_cifar_animals(output_dir: Path = DEMO_DATA_DIR, max_per_class: int = 1000) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_classes = [path for path in output_dir.iterdir() if path.is_dir()]
    if existing_classes and any(path.glob("*.png") for path in existing_classes):
        return output_dir

    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.cifar10.load_data()
    images = np.concatenate([x_train, x_test], axis=0)
    labels = np.concatenate([y_train, y_test], axis=0).reshape(-1)

    counts = {class_name: 0 for class_name in ANIMAL_CLASSES}
    for image_array, label_index in zip(images, labels):
        class_name = CIFAR10_CLASSES[int(label_index)]
        if class_name not in ANIMAL_CLASSES:
            continue
        if max_per_class > 0 and counts[class_name] >= max_per_class:
            continue

        class_dir = output_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        image_path = class_dir / f"{class_name}_{counts[class_name]:04d}.png"
        Image.fromarray(image_array).save(image_path)
        counts[class_name] += 1

        if max_per_class > 0 and all(count >= max_per_class for count in counts.values()):
            break

    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepara un dataset demo de animales usando CIFAR-10.")
    parser.add_argument("--output-dir", type=Path, default=DEMO_DATA_DIR)
    parser.add_argument(
        "--max-per-class",
        type=int,
        default=1000,
        help="Imagenes por clase. Usa 0 para guardar todas las imagenes disponibles.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = prepare_cifar_animals(args.output_dir, args.max_per_class)
    print(f"Dataset demo listo en: {output_dir}")


if __name__ == "__main__":
    main()
