from __future__ import annotations

import argparse
import json
from pathlib import Path

import tensorflow as tf

from src.config import DEMO_DATA_DIR, EXTENDED_REAL_DATA_DIR, MODELS_DIR, REAL_DATA_DIR, REPORTS_DIR
from src.data import load_datasets
from src.models import get_model
from src.plots import dataset_predictions, save_confusion_matrix, save_training_curves
from src.prepare_cifar_animals import prepare_cifar_animals
from src.prepare_extended_real_animals import prepare_extended_real_animals
from src.prepare_real_animals import prepare_real_animals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Entrena un reconocedor de animales.")
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=EXTENDED_REAL_DATA_DIR,
        help="Carpeta con subcarpetas por clase. Por defecto usa el dataset real ampliado de 5 animales.",
    )
    parser.add_argument(
        "--model",
        choices=["baseline", "transfer"],
        default="transfer",
        help="baseline = CNN simple, transfer = MobileNetV2 mejorado.",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--fine-tune", action="store_true", help="Ajusta las ultimas capas de MobileNetV2.")
    parser.add_argument(
        "--output-prefix",
        default=None,
        help="Prefijo para guardar modelo y reportes. Por defecto usa el nombre del modelo.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.data_dir == REAL_DATA_DIR:
        prepare_real_animals(args.data_dir)
    elif args.data_dir == EXTENDED_REAL_DATA_DIR:
        prepare_extended_real_animals(args.data_dir, skip_downloads=True)
    elif args.data_dir == DEMO_DATA_DIR:
        prepare_cifar_animals(args.data_dir)

    train_ds, val_ds, class_names = load_datasets(args.data_dir)
    output_prefix = args.output_prefix or ("transfer_extended" if args.data_dir == EXTENDED_REAL_DATA_DIR else args.model)

    model = get_model(args.model, num_classes=len(class_names), fine_tune=args.fine_tune)
    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_accuracy",
            patience=4,
            restore_best_weights=True,
        ),
        tf.keras.callbacks.ModelCheckpoint(
            filepath=MODELS_DIR / f"{output_prefix}_best.keras",
            monitor="val_accuracy",
            save_best_only=True,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=args.epochs,
        callbacks=callbacks,
    )

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / f"{output_prefix}_final.keras"
    model.save(model_path)

    loss, accuracy = model.evaluate(val_ds, verbose=0)
    y_true, y_pred = dataset_predictions(model, val_ds)
    save_training_curves(history, REPORTS_DIR / f"{output_prefix}_curvas.png")
    save_confusion_matrix(y_true, y_pred, class_names, REPORTS_DIR / f"{output_prefix}_matriz_confusion.png")

    metrics = {
        "model": args.model,
        "fine_tune": args.fine_tune,
        "validation_loss": float(loss),
        "validation_accuracy": float(accuracy),
        "classes": class_names,
        "saved_model": str(model_path),
    }
    metrics_path = REPORTS_DIR / f"{output_prefix}_metricas.json"
    metrics_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    print("\nEntrenamiento terminado")
    print(f"Modelo guardado: {model_path}")
    print(f"Accuracy de validacion: {accuracy:.4f}")
    print(f"Metricas: {metrics_path}")


if __name__ == "__main__":
    main()
