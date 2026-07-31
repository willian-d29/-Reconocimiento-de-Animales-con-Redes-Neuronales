from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from PIL import Image

from src.config import GENERAL_EXAMPLES_DIR


SAMPLE_IMAGES = [
    {
        "label": "elefante",
        "file": "elefante.jpg",
        "url": "https://commons.wikimedia.org/wiki/Special:FilePath/African_elephant.jpg",
        "source": "https://commons.wikimedia.org/wiki/File:African_elephant.jpg",
    },
    {
        "label": "leon",
        "file": "leon.jpg",
        "url": "https://commons.wikimedia.org/wiki/Special:FilePath/Lion_waiting_in_Namibia.jpg",
        "source": "https://commons.wikimedia.org/wiki/File:Lion_waiting_in_Namibia.jpg",
    },
    {
        "label": "caballo",
        "file": "caballo.jpg",
        "url": "https://commons.wikimedia.org/wiki/Special:FilePath/Friesian_horse.jpg",
        "source": "https://commons.wikimedia.org/wiki/File:Friesian_horse.jpg",
    },
    {
        "label": "aguila",
        "file": "aguila.jpg",
        "url": "https://commons.wikimedia.org/wiki/Special:FilePath/Haliaeetus_leucocephalus2.jpg",
        "source": "https://commons.wikimedia.org/wiki/File:Haliaeetus_leucocephalus2.jpg",
    },
    {
        "label": "tortuga",
        "file": "tortuga.jpg",
        "url": "https://commons.wikimedia.org/wiki/Special:FilePath/Green_turtle_swimming_over_coral_reefs_in_Kona.jpg",
        "source": "https://commons.wikimedia.org/wiki/File:Green_turtle_swimming_over_coral_reefs_in_Kona.jpg",
    },
    {
        "label": "tiburon",
        "file": "tiburon.jpg",
        "url": "https://commons.wikimedia.org/wiki/Special:FilePath/Carcharodon_carcharias.jpg",
        "source": "https://commons.wikimedia.org/wiki/File:Carcharodon_carcharias.jpg",
    },
]


def download_image(url: str, output_path: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "AnimalAI-course-project/1.0"})
    temp_path = output_path.with_suffix(".download")
    with urllib.request.urlopen(request, timeout=30) as response:
        temp_path.write_bytes(response.read())

    with Image.open(temp_path) as image:
        image = image.convert("RGB")
        image.thumbnail((1000, 1000), Image.Resampling.LANCZOS)
        image.save(output_path, "JPEG", quality=88)
    temp_path.unlink(missing_ok=True)


def prepare_general_examples(output_dir: Path = GENERAL_EXAMPLES_DIR) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    metadata = []

    for item in SAMPLE_IMAGES:
        class_dir = output_dir / item["label"]
        class_dir.mkdir(parents=True, exist_ok=True)
        image_path = class_dir / item["file"]
        if not image_path.exists():
            download_image(item["url"], image_path)
        metadata.append(
            {
                "label": item["label"],
                "file": str(image_path.relative_to(output_dir)),
                "source": item["source"],
            }
        )

    (output_dir / "sources.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return output_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Descarga ejemplos reales para el modo general de Pygame.")
    parser.add_argument("--output-dir", type=Path, default=GENERAL_EXAMPLES_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = prepare_general_examples(args.output_dir)
    print(f"Ejemplos generales listos en: {output_dir}")


if __name__ == "__main__":
    main()
