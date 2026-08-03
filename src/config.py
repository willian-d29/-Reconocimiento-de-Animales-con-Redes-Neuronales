from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
REAL_DATA_DIR = DATA_DIR / "processed" / "real_animals"
EXTENDED_REAL_DATA_DIR = DATA_DIR / "processed" / "real_animals_extended"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# Animals-10 commonly uses Italian folder names. These labels make outputs
# easier to understand in Spanish.
LABEL_TRANSLATIONS = {
    "cane": "perro",
    "cavallo": "caballo",
    "cats": "gato",
    "dogs": "perro",
    "elefante": "elefante",
    "farfalla": "mariposa",
    "gallina": "gallina",
    "gatto": "gato",
    "gato": "gato",
    "perro": "perro",
    "leon": "leon",
    "mariposa": "mariposa",
    "mucca": "vaca",
    "pecora": "oveja",
    "ragno": "arana",
    "scoiattolo": "ardilla",
}
