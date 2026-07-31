from __future__ import annotations

import argparse
import json
import random
import shutil
import urllib.parse
import urllib.request
from pathlib import Path

from PIL import Image, ImageEnhance, ImageOps

from src.config import DATA_DIR, EXTENDED_REAL_DATA_DIR, GENERAL_EXAMPLES_DIR, REAL_DATA_DIR, SEED
from src.prepare_general_examples import prepare_general_examples
from src.prepare_real_animals import prepare_real_animals


USER_AGENT = "AnimalAI-course-project/1.0 (educational local dataset)"
SEED_DIR = DATA_DIR / "raw" / "extended_real_seeds"

BASE_CLASSES = {
    "gato": REAL_DATA_DIR / "cats",
    "perro": REAL_DATA_DIR / "dogs",
}

CURATED_IMAGES = {
    "caballo": [
        "Friesian_horse.jpg",
        "Domestic_horse_at_Suryachaur_and_the_mountains_in_the_back1.jpg",
        "Kazakh_shepard_with_dogs_and_horse.jpg",
    ],
    "leon": [
        "Lion_waiting_in_Namibia.jpg",
        "Lion_%28Panthera_leo%29_male_6y.jpg",
        "Lion_%28Panthera_leo%29_male_and_cub_Etosha.jpg",
        "002_The_lion_king_Snyggve_in_the_Serengeti_National_Park_Photo_by_Giles_Laurent.jpg",
        "011_The_lion_king_Tryggve_in_the_Serengeti_National_Park_Photo_by_Giles_Laurent.jpg",
    ],
    "elefante": [
        "African_elephant.jpg",
        "Elephant_running.jpg",
        "Sitting_Asian_elephant_%28Elephas_maximus%29_bathing_in_Tad_Lo_river%2C_Laos.jpg",
        "Sri_Lankan_elephant_%28Elephas_maximus_maximus%29_female_and_young_6.jpg",
        "Elefantes_africanos_de_sabana_%28Loxodonta_africana%29%2C_Elephant_Sands%2C_Botsuana%2C_2018-07-28%2C_DD_114-117_PAN.jpg",
    ],
}


def file_path_url(file_name: str) -> str:
    return f"https://commons.wikimedia.org/wiki/Special:FilePath/{file_name}?width=1000"


def download_image(url: str, output_path: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    temp_path = output_path.with_suffix(".download")
    with urllib.request.urlopen(request, timeout=30) as response:
        temp_path.write_bytes(response.read())

    with Image.open(temp_path) as image:
        image = image.convert("RGB")
        image.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        image.save(output_path, "JPEG", quality=90)
    temp_path.unlink(missing_ok=True)


def copy_local_example_seed(class_name: str, class_seed_dir: Path) -> list[dict[str, str]]:
    metadata: list[dict[str, str]] = []
    local_dir = GENERAL_EXAMPLES_DIR / class_name
    if not local_dir.exists():
        return metadata
    for source in sorted(local_dir.glob("*.jpg"))[:1]:
        target = class_seed_dir / f"{class_name}_local_seed.jpg"
        if not target.exists():
            shutil.copy2(source, target)
        metadata.append(
            {
                "label": class_name,
                "file": str(target.relative_to(SEED_DIR)),
                "source": str(source),
            }
        )
    return metadata


def prepare_seed_images(skip_downloads: bool = False) -> list[dict[str, str]]:
    metadata: list[dict[str, str]] = []
    if skip_downloads:
        try:
            prepare_general_examples(GENERAL_EXAMPLES_DIR)
        except Exception:
            pass
    for class_name, file_names in CURATED_IMAGES.items():
        class_seed_dir = SEED_DIR / class_name
        class_seed_dir.mkdir(parents=True, exist_ok=True)
        metadata.extend(copy_local_example_seed(class_name, class_seed_dir))
        if skip_downloads:
            continue
        for index, file_name in enumerate(file_names):
            output_path = class_seed_dir / f"{class_name}_seed_{index:02d}.jpg"
            if not output_path.exists():
                try:
                    download_image(file_path_url(file_name), output_path)
                except Exception as exc:
                    print(f"No se pudo descargar {class_name}/{file_name}: {exc}")
                    output_path.unlink(missing_ok=True)
                    continue
            metadata.append(
                {
                    "label": class_name,
                    "file": str(output_path.relative_to(SEED_DIR)),
                    "source": f"https://commons.wikimedia.org/wiki/File:{urllib.parse.quote(file_name)}",
                }
            )
    return metadata


def reset_output(output_dir: Path) -> None:
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)


def copy_base_images(output_dir: Path, max_per_class: int) -> None:
    prepare_real_animals(REAL_DATA_DIR)
    for class_name, source_dir in BASE_CLASSES.items():
        target_dir = output_dir / class_name
        target_dir.mkdir(parents=True, exist_ok=True)
        for index, source in enumerate(sorted(source_dir.glob("*.jpg"))[:max_per_class]):
            shutil.copy2(source, target_dir / f"{class_name}_{index:04d}.jpg")


def augment_image(image: Image.Image, rng: random.Random) -> Image.Image:
    image = ImageOps.exif_transpose(image).convert("RGB")
    width, height = image.size
    crop_ratio = rng.uniform(0.82, 1.0)
    crop_w = max(1, int(width * crop_ratio))
    crop_h = max(1, int(height * crop_ratio))
    left = rng.randint(0, max(0, width - crop_w))
    top = rng.randint(0, max(0, height - crop_h))
    image = image.crop((left, top, left + crop_w, top + crop_h))

    if rng.random() < 0.5:
        image = ImageOps.mirror(image)

    angle = rng.uniform(-8, 8)
    image = image.rotate(angle, resample=Image.Resampling.BICUBIC, expand=False)
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.9, 1.12))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.9, 1.15))
    image = ImageEnhance.Color(image).enhance(rng.uniform(0.92, 1.12))
    image.thumbnail((900, 900), Image.Resampling.LANCZOS)
    return image


def build_augmented_class(output_dir: Path, class_name: str, max_per_class: int) -> None:
    rng = random.Random(f"{SEED}-{class_name}")
    seed_paths = sorted((SEED_DIR / class_name).glob("*.jpg"))
    if not seed_paths:
        raise FileNotFoundError(f"No hay semillas reales para {class_name}")

    target_dir = output_dir / class_name
    target_dir.mkdir(parents=True, exist_ok=True)

    for index in range(max_per_class):
        seed_path = seed_paths[index % len(seed_paths)]
        with Image.open(seed_path) as image:
            augmented = augment_image(image, rng)
            augmented.save(target_dir / f"{class_name}_{index:04d}.jpg", "JPEG", quality=88)


def prepare_extended_real_animals(
    output_dir: Path = EXTENDED_REAL_DATA_DIR,
    max_per_class: int = 60,
    force: bool = False,
    skip_downloads: bool = False,
) -> Path:
    expected_classes = set(BASE_CLASSES) | set(CURATED_IMAGES)
    existing_classes = {path.name for path in output_dir.glob("*") if path.is_dir()}
    if not force and expected_classes <= existing_classes:
        if all(len(list((output_dir / class_name).glob("*.jpg"))) >= max_per_class for class_name in expected_classes):
            return output_dir

    reset_output(output_dir)
    metadata = prepare_seed_images(skip_downloads=skip_downloads)
    copy_base_images(output_dir, max_per_class)
    for class_name in CURATED_IMAGES:
        build_augmented_class(output_dir, class_name, max_per_class)

    (output_dir / "sources.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    counts = {path.name: len(list(path.glob("*.jpg"))) for path in sorted(output_dir.iterdir()) if path.is_dir()}
    print(f"Dataset real ampliado listo: {counts}")
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepara un dataset real ampliado con 5 animales.")
    parser.add_argument("--output-dir", type=Path, default=EXTENDED_REAL_DATA_DIR)
    parser.add_argument("--max-per-class", type=int, default=60)
    parser.add_argument("--force", action="store_true", help="Recrea el dataset ampliado desde cero.")
    parser.add_argument("--skip-downloads", action="store_true", help="Usa solo semillas reales ya descargadas.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = prepare_extended_real_animals(
        args.output_dir,
        args.max_per_class,
        force=args.force,
        skip_downloads=args.skip_downloads,
    )
    print(f"Ruta: {output_dir}")


if __name__ == "__main__":
    main()
