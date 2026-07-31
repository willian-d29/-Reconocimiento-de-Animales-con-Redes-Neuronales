from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import DEMO_DATA_DIR, EXTENDED_REAL_DATA_DIR, IMAGE_SIZE, LABEL_TRANSLATIONS, MODELS_DIR, REAL_DATA_DIR
from src.data import validate_dataset_dir
from src.prepare_cifar_animals import prepare_cifar_animals
from src.prepare_extended_real_animals import prepare_extended_real_animals
from src.prepare_real_animals import prepare_real_animals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predice el animal de una imagen.")
    parser.add_argument("image", type=Path, help="Ruta de la imagen a clasificar.")
    parser.add_argument("--data-dir", type=Path, default=EXTENDED_REAL_DATA_DIR)
    parser.add_argument("--model-path", type=Path, default=MODELS_DIR / "transfer_extended_final.keras")
    return parser.parse_args()


def load_class_names(dataset_dir: Path) -> list[str]:
    validate_dataset_dir(dataset_dir)
    return sorted(path.name for path in dataset_dir.iterdir() if path.is_dir())


def main() -> None:
    args = parse_args()
    if not args.image.exists():
        raise FileNotFoundError(f"No existe la imagen: {args.image}")
    if args.data_dir == REAL_DATA_DIR:
        prepare_real_animals(args.data_dir)
    elif args.data_dir == EXTENDED_REAL_DATA_DIR:
        prepare_extended_real_animals(args.data_dir, skip_downloads=True)
    elif args.data_dir == DEMO_DATA_DIR:
        prepare_cifar_animals(args.data_dir)

    class_names = load_class_names(args.data_dir)
    model = tf.keras.models.load_model(args.model_path)

    image = tf.keras.utils.load_img(args.image, target_size=IMAGE_SIZE)
    image_array = tf.keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)

    probabilities = model.predict(image_array, verbose=0)[0]
    best_index = int(np.argmax(probabilities))
    raw_label = class_names[best_index]
    label = LABEL_TRANSLATIONS.get(raw_label, raw_label)
    confidence = float(probabilities[best_index]) * 100

    print(f"Animal reconocido: {label}")
    print(f"Confianza: {confidence:.2f}%")


if __name__ == "__main__":
    main()
