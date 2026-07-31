from __future__ import annotations

from pathlib import Path

import tensorflow as tf

from src.config import BATCH_SIZE, IMAGE_SIZE, SEED


def validate_dataset_dir(dataset_dir: Path) -> None:
    if not dataset_dir.exists():
        raise FileNotFoundError(
            f"No existe el dataset en: {dataset_dir}\n"
            "Descarga Animals-10 desde Kaggle y coloca las carpetas de clases ahi."
        )

    class_dirs = [path for path in dataset_dir.iterdir() if path.is_dir()]
    if len(class_dirs) < 2:
        raise ValueError(
            "El dataset debe tener una carpeta por clase, por ejemplo: "
            "data/raw/animals10/perro, data/raw/animals10/gato, etc."
        )


def load_datasets(
    dataset_dir: Path,
    validation_split: float = 0.2,
    batch_size: int = BATCH_SIZE,
    image_size: tuple[int, int] = IMAGE_SIZE,
) -> tuple[tf.data.Dataset, tf.data.Dataset, list[str]]:
    validate_dataset_dir(dataset_dir)

    train_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=validation_split,
        subset="training",
        seed=SEED,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="categorical",
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        dataset_dir,
        validation_split=validation_split,
        subset="validation",
        seed=SEED,
        image_size=image_size,
        batch_size=batch_size,
        label_mode="categorical",
    )

    class_names = train_ds.class_names
    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().shuffle(1000, seed=SEED).prefetch(autotune)
    val_ds = val_ds.cache().prefetch(autotune)
    return train_ds, val_ds, class_names
