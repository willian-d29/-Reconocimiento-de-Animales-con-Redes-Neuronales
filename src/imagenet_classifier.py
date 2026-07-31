from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import IMAGE_SIZE


ANIMAL_WORDS = {
    "dog",
    "cat",
    "bird",
    "horse",
    "zebra",
    "elephant",
    "bear",
    "lion",
    "tiger",
    "leopard",
    "cheetah",
    "jaguar",
    "wolf",
    "fox",
    "hyena",
    "monkey",
    "ape",
    "gorilla",
    "chimpanzee",
    "orangutan",
    "lemur",
    "rabbit",
    "hare",
    "squirrel",
    "hamster",
    "mouse",
    "rat",
    "beaver",
    "otter",
    "badger",
    "skunk",
    "weasel",
    "mink",
    "ferret",
    "pig",
    "hog",
    "boar",
    "cow",
    "ox",
    "bull",
    "bison",
    "buffalo",
    "sheep",
    "ram",
    "goat",
    "deer",
    "antelope",
    "camel",
    "llama",
    "fish",
    "shark",
    "ray",
    "eel",
    "trout",
    "sturgeon",
    "goldfish",
    "frog",
    "toad",
    "turtle",
    "lizard",
    "snake",
    "crocodile",
    "alligator",
    "spider",
    "scorpion",
    "butterfly",
    "bee",
    "ant",
    "grasshopper",
    "cricket",
    "cockroach",
    "crab",
    "lobster",
    "snail",
    "slug",
    "jellyfish",
    "starfish",
    "penguin",
    "ostrich",
    "hen",
    "rooster",
    "duck",
    "goose",
    "swan",
    "eagle",
    "hawk",
    "vulture",
    "owl",
    "parrot",
    "macaw",
    "peacock",
    "flamingo",
    "pelican",
    "hummingbird",
}

DOG_BREEDS = {
    "affenpinscher",
    "basenji",
    "beagle",
    "bloodhound",
    "borzoi",
    "boxer",
    "chihuahua",
    "chow",
    "clumber",
    "collie",
    "dalmatian",
    "dhole",
    "dingo",
    "doberman",
    "elkhound",
    "groenendael",
    "keeshond",
    "komondor",
    "kuvasz",
    "leonberg",
    "malamute",
    "malinois",
    "mastiff",
    "newfoundland",
    "otterhound",
    "papillon",
    "pekinese",
    "pinscher",
    "pomeranian",
    "pug",
    "rottweiler",
    "saluki",
    "samoyed",
    "schipperke",
    "schnauzer",
    "setter",
    "shepherd",
    "terrier",
    "vizsla",
    "weimaraner",
    "whippet",
}

SPANISH_LABELS = {
    "tabby": "gato atigrado",
    "tiger_cat": "gato atigrado",
    "persian_cat": "gato persa",
    "siamese_cat": "gato siames",
    "egyptian_cat": "gato egipcio",
    "shih_tzu": "perro (shih tzu)",
    "lynx": "lince",
    "red_fox": "zorro rojo",
    "grey_fox": "zorro gris",
    "arctic_fox": "zorro artico",
    "timber_wolf": "lobo",
    "grey_wolf": "lobo gris",
    "white_wolf": "lobo blanco",
    "tiger": "tigre",
    "lion": "leon",
    "cheetah": "guepardo",
    "jaguar": "jaguar",
    "leopard": "leopardo",
    "brown_bear": "oso pardo",
    "black_bear": "oso negro",
    "ice_bear": "oso polar",
    "sloth_bear": "oso bezudo",
    "zebra": "cebra",
    "elephant": "elefante",
    "african_elephant": "elefante africano",
    "indian_elephant": "elefante asiatico",
    "horse": "caballo",
    "sorrel": "caballo",
    "cow": "vaca",
    "ox": "buey",
    "water_buffalo": "bufalo",
    "bison": "bisonte",
    "ram": "carnero",
    "bighorn": "carnero salvaje",
    "ibex": "cabra montes",
    "gazelle": "gacela",
    "llama": "llama",
    "hog": "cerdo",
    "wild_boar": "jabali",
    "warthog": "facocero",
    "guinea_pig": "cuy",
    "hamster": "hamster",
    "beaver": "castor",
    "otter": "nutria",
    "hare": "liebre",
    "rabbit": "conejo",
    "squirrel": "ardilla",
    "gorilla": "gorila",
    "chimpanzee": "chimpance",
    "orangutan": "orangutan",
    "lemur": "lemur",
    "koala": "koala",
    "panda": "panda",
    "frog": "rana",
    "tree_frog": "rana arboricola",
    "tailed_frog": "rana",
    "bullfrog": "rana toro",
    "turtle": "tortuga",
    "box_turtle": "tortuga",
    "loggerhead": "tortuga marina",
    "leatherback_turtle": "tortuga laud",
    "lizard": "lagarto",
    "iguana": "iguana",
    "chameleon": "camaleon",
    "crocodile": "cocodrilo",
    "alligator": "caiman",
    "snake": "serpiente",
    "python": "piton",
    "boa": "boa",
    "goldfish": "pez dorado",
    "shark": "tiburon",
    "great_white_shark": "tiburon blanco",
    "tiger_shark": "tiburon tigre",
    "hammerhead": "tiburon martillo",
    "electric_ray": "raya electrica",
    "stingray": "mantarraya",
    "eel": "anguila",
    "penguin": "pinguino",
    "ostrich": "avestruz",
    "hen": "gallina",
    "cock": "gallo",
    "duck": "pato",
    "goose": "ganso",
    "swan": "cisne",
    "eagle": "aguila",
    "bald_eagle": "aguila calva",
    "vulture": "buitre",
    "owl": "buho",
    "macaw": "guacamayo",
    "lorikeet": "loro",
    "peacock": "pavo real",
    "flamingo": "flamenco",
    "pelican": "pelicano",
    "hummingbird": "colibri",
    "butterfly": "mariposa",
    "bee": "abeja",
    "ant": "hormiga",
    "grasshopper": "saltamontes",
    "cricket": "grillo",
    "cockroach": "cucaracha",
    "spider": "arana",
    "scorpion": "escorpion",
    "crab": "cangrejo",
    "lobster": "langosta",
    "snail": "caracol",
    "slug": "babosa",
    "jellyfish": "medusa",
    "starfish": "estrella de mar",
}


def load_imagenet_model():
    return tf.keras.applications.MobileNetV2(weights="imagenet")


def humanize_label(raw_label: str) -> str:
    if raw_label in SPANISH_LABELS:
        return SPANISH_LABELS[raw_label]

    clean = raw_label.replace("-", "_").lower()
    if clean in SPANISH_LABELS:
        return SPANISH_LABELS[clean]

    words = clean.split("_")
    if "dog" in words or any(
        word in DOG_BREEDS or word in {"retriever", "terrier", "spaniel", "poodle", "hound"} for word in words
    ):
        return f"perro ({clean.replace('_', ' ')})"
    if "cat" in words:
        return f"gato ({clean.replace('_', ' ')})"
    if any(word in ANIMAL_WORDS for word in words):
        return clean.replace("_", " ")
    return clean.replace("_", " ")


def predict_general(model, image_path: Path, top: int = 5) -> list[tuple[str, float]]:
    image = tf.keras.utils.load_img(image_path, target_size=IMAGE_SIZE)
    image_array = tf.keras.utils.img_to_array(image)
    image_array = np.expand_dims(image_array, axis=0)
    image_array = tf.keras.applications.mobilenet_v2.preprocess_input(image_array)
    predictions = model.predict(image_array, verbose=0)
    decoded = tf.keras.applications.mobilenet_v2.decode_predictions(predictions, top=top)[0]
    return [(humanize_label(label), float(score) * 100) for _, label, score in decoded]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reconocimiento general de animales reales con ImageNet.")
    parser.add_argument("image", type=Path)
    parser.add_argument("--top", type=int, default=5)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model = load_imagenet_model()
    for label, score in predict_general(model, args.image, top=args.top):
        print(f"{label}: {score:.2f}%")


if __name__ == "__main__":
    main()
