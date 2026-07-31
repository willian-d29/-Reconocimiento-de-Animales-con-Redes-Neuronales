from __future__ import annotations

import argparse
from pathlib import Path

import tensorflow as tf
from sklearn.metrics import classification_report

from src.config import DEMO_DATA_DIR, EXTENDED_REAL_DATA_DIR, MODELS_DIR, REAL_DATA_DIR, REPORTS_DIR
from src.data import load_datasets
from src.plots import dataset_predictions, save_confusion_matrix
from src.prepare_cifar_animals import prepare_cifar_animals
from src.prepare_extended_real_animals import prepare_extended_real_animals
from src.prepare_real_animals import prepare_real_animals


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evalua un modelo entrenado.")
    parser.add_argument("--data-dir", type=Path, default=EXTENDED_REAL_DATA_DIR)
    parser.add_argument("--model-path", type=Path, default=MODELS_DIR / "transfer_extended_final.keras")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.data_dir == REAL_DATA_DIR:
        prepare_real_animals(args.data_dir)
    elif args.data_dir == EXTENDED_REAL_DATA_DIR:
        prepare_extended_real_animals(args.data_dir, skip_downloads=True)
    elif args.data_dir == DEMO_DATA_DIR:
        prepare_cifar_animals(args.data_dir)

    _, val_ds, class_names = load_datasets(args.data_dir)
    model = tf.keras.models.load_model(args.model_path)

    loss, accuracy = model.evaluate(val_ds, verbose=0)
    y_true, y_pred = dataset_predictions(model, val_ds)
    report = classification_report(y_true, y_pred, target_names=class_names)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = REPORTS_DIR / "classification_report.txt"
    report_path.write_text(report, encoding="utf-8")
    save_confusion_matrix(y_true, y_pred, class_names, REPORTS_DIR / "matriz_confusion.png")

    print(f"Loss: {loss:.4f}")
    print(f"Accuracy: {accuracy:.4f}")
    print(report)
    print(f"Reporte guardado en: {report_path}")


if __name__ == "__main__":
    main()
