from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
DEMO_DATA_DIR = DATA_DIR / "processed" / "cifar_animals"
REAL_DATA_DIR = DATA_DIR / "processed" / "real_animals"
EXTENDED_REAL_DATA_DIR = DATA_DIR / "processed" / "real_animals_extended"
GENERAL_EXAMPLES_DIR = DATA_DIR / "processed" / "general_examples"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32
SEED = 42

# Animals-10 commonly uses Italian folder names. These labels make outputs
# easier to understand in Spanish.
LABEL_TRANSLATIONS = {
    "bird": "ave",
    "cane": "perro",
    "cavallo": "caballo",
    "cat": "gato",
    "cats": "gato",
    "deer": "venado",
    "dog": "perro",
    "dogs": "perro",
    "elefante": "elefante",
    "farfalla": "mariposa",
    "frog": "rana",
    "gallina": "gallina",
    "gatto": "gato",
    "horse": "caballo",
    "gato": "gato",
    "perro": "perro",
    "aguila": "aguila",
    "leon": "leon",
    "mariposa": "mariposa",
    "mucca": "vaca",
    "pecora": "oveja",
    "ragno": "arana",
    "scoiattolo": "ardilla",
    "tiburon": "tiburon",
    "tortuga": "tortuga",
}
