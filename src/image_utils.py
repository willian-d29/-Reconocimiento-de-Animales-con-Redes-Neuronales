from __future__ import annotations

import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image, ImageOps

from src.config import IMAGE_SIZE


SUPPORTED_IMAGE_EXTENSIONS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
    ".heic",
    ".heif",
    ".gif",
    ".jfif",
}


def open_rgb_image(path: Path) -> Image.Image:
    try:
        with Image.open(path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    except Exception as original_error:
        if path.suffix.lower() not in {".heic", ".heif"} or platform.system() != "Darwin":
            raise original_error
        return convert_macos_image(path)


def convert_macos_image(path: Path) -> Image.Image:
    temp_file = tempfile.NamedTemporaryFile(suffix=".jpg", delete=False)
    temp_path = Path(temp_file.name)
    temp_file.close()
    try:
        result = subprocess.run(
            ["sips", "-s", "format", "jpeg", str(path), "--out", str(temp_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode != 0:
            raise OSError(result.stderr.strip() or "No se pudo convertir la imagen HEIC/HEIF.")
        with Image.open(temp_path) as image:
            return ImageOps.exif_transpose(image).convert("RGB")
    finally:
        temp_path.unlink(missing_ok=True)


def image_array_for_model(path: Path) -> np.ndarray:
    image = open_rgb_image(path).resize(IMAGE_SIZE)
    image_array = tf.keras.utils.img_to_array(image)
    return np.expand_dims(image_array, axis=0)


def validate_image_file(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(f"No existe la imagen: {path}")
    if path.suffix.lower() not in SUPPORTED_IMAGE_EXTENSIONS:
        raise ValueError("Formato no compatible. Usa JPG, PNG, WEBP, TIFF, GIF o HEIC.")
    open_rgb_image(path)
