from __future__ import annotations

import argparse
import os
import platform
import subprocess
from dataclasses import dataclass
from pathlib import Path

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np
import pygame
import tensorflow as tf
from PIL import Image

from src.config import EXTENDED_REAL_DATA_DIR, GENERAL_EXAMPLES_DIR, IMAGE_SIZE, LABEL_TRANSLATIONS, MODELS_DIR, REAL_DATA_DIR
from src.data import validate_dataset_dir
from src.imagenet_classifier import load_imagenet_model, predict_general
from src.prepare_general_examples import prepare_general_examples
from src.prepare_extended_real_animals import prepare_extended_real_animals
from src.prepare_real_animals import prepare_real_animals


WIDTH = 1240
HEIGHT = 780
FPS = 30
MODEL_PATH = MODELS_DIR / "transfer_extended_final.keras"
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

BG = (245, 247, 249)
SURFACE = (255, 255, 255)
SIDEBAR = (36, 43, 50)
SIDEBAR_SOFT = (49, 58, 66)
INK = (30, 36, 42)
MUTED = (98, 109, 120)
SUBTLE = (238, 242, 245)
LINE = (213, 222, 230)
TEAL = (30, 124, 112)
TEAL_DARK = (22, 96, 87)
RUST = (186, 92, 58)
AMBER = (218, 154, 67)
WARN = (160, 62, 48)
SUCCESS = (40, 132, 91)
WHITE = (255, 255, 255)


@dataclass
class Button:
    rect: pygame.Rect
    text: str
    action: str
    kind: str = "primary"
    enabled: bool = True


@dataclass
class AnimalImage:
    path: Path
    label: str
    thumbnail: pygame.Surface
    rect: pygame.Rect


def class_names(dataset_dir: Path = REAL_DATA_DIR) -> list[str]:
    validate_dataset_dir(dataset_dir)
    return sorted(path.name for path in dataset_dir.iterdir() if path.is_dir())


def readable_label(label: str) -> str:
    return LABEL_TRANSLATIONS.get(label, label)


def find_demo_images(dataset_dir: Path, max_per_class: int = 3) -> list[Path]:
    paths: list[Path] = []
    for class_dir in sorted(path for path in dataset_dir.iterdir() if path.is_dir()):
        class_images = [
            path
            for path in sorted(class_dir.iterdir())
            if path.suffix.lower() in IMAGE_EXTENSIONS
        ]
        paths.extend(class_images[:max_per_class])
    return paths


def find_gallery_images(dataset_dir: Path) -> list[Path]:
    dataset_examples = find_demo_images(dataset_dir, max_per_class=1)
    trained_labels = {path.parent.name for path in dataset_examples}
    try:
        prepare_general_examples(GENERAL_EXAMPLES_DIR)
        general_examples = [
            path
            for path in find_demo_images(GENERAL_EXAMPLES_DIR, max_per_class=1)
            if path.parent.name not in trained_labels
        ]
    except Exception:
        general_examples = []
    return (dataset_examples + general_examples)[:8]


def load_image_for_model(path: Path) -> np.ndarray:
    image = Image.open(path).convert("RGB").resize(IMAGE_SIZE)
    image_array = tf.keras.utils.img_to_array(image)
    return np.expand_dims(image_array, axis=0)


def predict_path(model, path: Path, labels: list[str]) -> list[tuple[str, float]]:
    probabilities = model.predict(load_image_for_model(path), verbose=0)[0]
    ranking = np.argsort(probabilities)[::-1]
    results: list[tuple[str, float]] = []
    for index in ranking[:3]:
        raw_label = labels[int(index)]
        results.append((readable_label(raw_label), float(probabilities[int(index)]) * 100))
    return results


def make_thumbnail(path: Path, size: tuple[int, int]) -> pygame.Surface:
    image = Image.open(path).convert("RGB")
    image.thumbnail(size, Image.Resampling.LANCZOS)
    surface = pygame.image.fromstring(image.tobytes(), image.size, "RGB")
    thumb = pygame.Surface(size)
    thumb.fill((249, 251, 252))
    thumb.blit(surface, surface.get_rect(center=thumb.get_rect().center))
    return thumb


def make_preview(path: Path, max_size: tuple[int, int]) -> pygame.Surface:
    image = Image.open(path).convert("RGB")
    image.thumbnail(max_size, Image.Resampling.LANCZOS)
    return pygame.image.fromstring(image.tobytes(), image.size, "RGB")


def choose_image_file() -> Path | None:
    if platform.system() == "Darwin":
        script = """
        set imageFile to choose file with prompt "Selecciona una imagen de animal" of type {"public.image"}
        POSIX path of imageFile
        """
        result = subprocess.run(
            ["osascript", "-e", script],
            capture_output=True,
            text=True,
            check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            return Path(result.stdout.strip())
        return None
    return None


def text_lines(font: pygame.font.Font, text: str, max_width: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip()
        if font.size(candidate)[0] <= max_width:
            current = candidate
        else:
            if current:
                lines.append(current)
            current = word
    if current:
        lines.append(current)
    return lines


class AnimalRecognizerApp:
    def __init__(self, dataset_dir: Path, model_path: Path) -> None:
        pygame.init()
        pygame.display.set_caption("Reconocimiento de Animales")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()

        self.font = pygame.font.SysFont("Arial", 17)
        self.small = pygame.font.SysFont("Arial", 14)
        self.tiny = pygame.font.SysFont("Arial", 12)
        self.title = pygame.font.SysFont("Arial", 28, bold=True)
        self.sidebar_title = pygame.font.SysFont("Arial", 22, bold=True)
        self.heading = pygame.font.SysFont("Arial", 20, bold=True)
        self.big_result = pygame.font.SysFont("Arial", 42, bold=True)

        self.dataset_dir = dataset_dir
        self.model_path = model_path
        if self.dataset_dir == REAL_DATA_DIR:
            prepare_real_animals(self.dataset_dir)
        elif self.dataset_dir == EXTENDED_REAL_DATA_DIR:
            prepare_extended_real_animals(self.dataset_dir, skip_downloads=True)
        self.labels = class_names(self.dataset_dir)
        self.message = ""
        self.model = self.load_compatible_model()
        self.general_model = None

        self.mode = "single"
        self.result_source = "custom"
        self.selected_path: Path | None = None
        self.selected_preview: pygame.Surface | None = None
        self.predictions: list[tuple[str, float]] = []
        self.batch_results: list[tuple[str, str, float]] = []
        self.custom_image = False
        self.general_example = False
        if not self.message:
            self.message = (
                "Listo. Selecciona un ejemplo o abre una imagen propia."
                if self.model is not None
                else "No encontre el modelo. Entrena primero con: python -m src.train --model transfer --epochs 5"
            )

        self.buttons = self.build_buttons()
        self.gallery = self.build_gallery()
        if self.gallery:
            self.select_image(self.gallery[0].path, clear_message=False)

    def load_compatible_model(self):
        if not self.model_path.exists():
            return None
        model = tf.keras.models.load_model(self.model_path)
        output_classes = int(model.output_shape[-1])
        if output_classes != len(self.labels):
            self.message = (
                "El modelo guardado no coincide con el dataset real. "
                "Reentrena con: python -m src.train --model transfer --epochs 5"
            )
            return None
        return model

    def build_buttons(self) -> list[Button]:
        return [
            Button(pygame.Rect(24, 154, 212, 42), "Imagen individual", "mode_single", "nav"),
            Button(pygame.Rect(24, 204, 212, 42), "Reconocer grupo", "mode_group", "nav"),
            Button(pygame.Rect(24, 306, 212, 44), "Reconocer imagen", "predict", "primary", self.model is not None),
            Button(pygame.Rect(24, 360, 212, 44), "Reconocer general", "imagenet", "secondary", True),
            Button(pygame.Rect(24, 414, 212, 44), "Abrir imagen", "open", "secondary", True),
            Button(pygame.Rect(24, 468, 212, 44), "Procesar grupo", "batch", "secondary", self.model is not None),
            Button(pygame.Rect(24, 522, 212, 44), "Limpiar resultados", "clear", "ghost", True),
            Button(pygame.Rect(24, 704, 212, 44), "Salir", "quit", "danger", True),
        ]

    def build_gallery(self) -> list[AnimalImage]:
        gallery: list[AnimalImage] = []
        start_x = 304
        start_y = 682
        thumb_w = 86
        thumb_h = 54
        gap_x = 18
        paths = find_gallery_images(self.dataset_dir)

        for index, path in enumerate(paths[:8]):
            col = index
            rect = pygame.Rect(
                start_x + col * (thumb_w + gap_x),
                start_y,
                thumb_w,
                thumb_h,
            )
            gallery.append(
                AnimalImage(
                    path=path,
                    label=readable_label(path.parent.name),
                    thumbnail=make_thumbnail(path, (thumb_w, thumb_h)),
                    rect=rect,
                )
            )
        return gallery

    def select_image(self, path: Path, clear_message: bool = True) -> None:
        self.selected_path = path
        try:
            self.selected_preview = make_preview(path, (544, 382))
            self.predictions = []
            self.custom_image = not path.is_relative_to(self.dataset_dir)
            self.general_example = path.is_relative_to(GENERAL_EXAMPLES_DIR)
            self.mode = "single"
            if clear_message:
                action = "Reconocer general" if self.general_example else "Reconocer imagen"
                self.message = f"Seleccionaste {readable_label(path.parent.name)}. Pulsa {action}."
        except Exception as exc:
            self.selected_path = None
            self.selected_preview = None
            self.predictions = []
            self.message = f"No pude abrir esa imagen: {exc}"

    def open_custom_image(self) -> None:
        path = choose_image_file()
        if path is None:
            self.message = "No se selecciono ninguna imagen."
            return
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            self.message = "El archivo elegido no parece ser una imagen compatible."
            return
        self.select_image(path)

    def recognize_selected(self) -> None:
        if self.model is None:
            self.message = "No hay modelo cargado. Entrena primero el modelo transfer."
            return
        if self.selected_path is None:
            self.message = "Selecciona una imagen antes de reconocer."
            return
        if self.general_example:
            self.message = "Este ejemplo no pertenece al dataset entrenado. Usa Reconocer general."
            return
        self.mode = "single"
        self.result_source = "custom"
        self.predictions = predict_path(self.model, self.selected_path, self.labels)
        best_label, best_score = self.predictions[0]
        self.message = f"Resultado: {best_label} con {best_score:.2f}% de confianza."

    def recognize_general(self) -> None:
        if self.selected_path is None:
            self.message = "Selecciona o abre una imagen antes de reconocer."
            return
        if self.general_model is None:
            self.message = "Cargando reconocedor general de animales reales..."
            self.draw()
            self.general_model = load_imagenet_model()
        self.mode = "single"
        self.result_source = "general"
        self.predictions = predict_general(self.general_model, self.selected_path, top=5)
        best_label, best_score = self.predictions[0]
        self.message = f"Reconocimiento general: {best_label} con {best_score:.2f}% de confianza."

    def recognize_batch(self) -> None:
        if self.model is None:
            self.message = "No hay modelo cargado. Entrena primero el modelo transfer."
            return
        self.mode = "group"
        self.batch_results = []
        needs_general_model = any(item.path.is_relative_to(GENERAL_EXAMPLES_DIR) for item in self.gallery)
        if needs_general_model and self.general_model is None:
            self.message = "Cargando reconocedor general para procesar el grupo..."
            self.draw()
            self.general_model = load_imagenet_model()

        for item in self.gallery:
            if item.path.is_relative_to(GENERAL_EXAMPLES_DIR) and self.general_model is not None:
                predictions = predict_general(self.general_model, item.path, top=1)
            else:
                predictions = predict_path(self.model, item.path, self.labels)
            label, score = predictions[0]
            self.batch_results.append((item.path.name, label, score))
        self.message = f"Grupo procesado: {len(self.batch_results)} ejemplos reconocidos."

    def clear_results(self) -> None:
        self.predictions = []
        self.batch_results = []
        self.message = "Resultados limpiados. Selecciona una imagen o procesa el grupo."

    def handle_action(self, action: str) -> bool:
        if action == "mode_single":
            self.mode = "single"
            self.message = "Modo imagen individual. Selecciona una imagen y reconocela."
        elif action == "mode_group":
            self.mode = "group"
            self.message = "Modo grupo. Pulsa Procesar grupo para clasificar ejemplos."
        elif action == "predict":
            self.recognize_selected()
        elif action == "imagenet":
            self.recognize_general()
        elif action == "batch":
            self.recognize_batch()
        elif action == "open":
            self.open_custom_image()
        elif action == "clear":
            self.clear_results()
        elif action == "quit":
            return False
        return True

    def draw_text(self, text: str, pos: tuple[int, int], font: pygame.font.Font, color=INK) -> None:
        self.screen.blit(font.render(text, True, color), pos)

    def draw_wrapped(self, text: str, rect: pygame.Rect, font: pygame.font.Font, color=INK) -> None:
        y = rect.y
        for line in text_lines(font, text, rect.width):
            self.draw_text(line, (rect.x, y), font, color)
            y += font.get_height() + 4

    def draw_panel(self, rect: pygame.Rect, title: str | None = None, subtitle: str | None = None) -> None:
        pygame.draw.rect(self.screen, SURFACE, rect, border_radius=8)
        pygame.draw.rect(self.screen, LINE, rect, 1, border_radius=8)
        if title:
            self.draw_text(title, (rect.x + 20, rect.y + 16), self.heading)
        if subtitle:
            self.draw_text(subtitle, (rect.x + 20, rect.y + 42), self.small, MUTED)

    def draw_button(self, button: Button) -> None:
        mouse = pygame.mouse.get_pos()
        active_nav = (button.action == "mode_single" and self.mode == "single") or (
            button.action == "mode_group" and self.mode == "group"
        )

        if not button.enabled:
            fill = (126, 136, 145)
            text_color = (225, 229, 232)
            border = fill
        elif button.kind == "nav":
            fill = TEAL if active_nav else SIDEBAR_SOFT
            text_color = WHITE
            border = fill
        elif button.kind == "primary":
            fill = TEAL
            text_color = WHITE
            border = TEAL
        elif button.kind == "secondary":
            fill = (243, 247, 247)
            text_color = TEAL_DARK
            border = (166, 207, 199)
        elif button.kind == "danger":
            fill = (84, 55, 52)
            text_color = (255, 236, 232)
            border = fill
        else:
            fill = SIDEBAR
            text_color = (226, 231, 235)
            border = (92, 103, 114)

        if button.enabled and button.rect.collidepoint(mouse):
            fill = tuple(max(0, channel - 12) for channel in fill)

        pygame.draw.rect(self.screen, fill, button.rect, border_radius=7)
        pygame.draw.rect(self.screen, border, button.rect, 1, border_radius=7)
        text = self.font.render(button.text, True, text_color)
        self.screen.blit(text, text.get_rect(center=button.rect.center))

    def draw_sidebar(self) -> None:
        pygame.draw.rect(self.screen, SIDEBAR, pygame.Rect(0, 0, 260, HEIGHT))
        pygame.draw.rect(self.screen, (28, 34, 40), pygame.Rect(0, 0, 260, 96))
        self.draw_text("Animal AI", (24, 24), self.sidebar_title, WHITE)
        self.draw_text("Reconocimiento visual", (26, 54), self.small, (184, 195, 204))

        self.draw_text("Navegacion", (24, 124), self.small, (178, 188, 197))
        self.draw_text("Acciones", (24, 276), self.small, (178, 188, 197))
        self.draw_text("Estado del modelo", (24, 584), self.small, (178, 188, 197))

        status_rect = pygame.Rect(24, 610, 212, 72)
        pygame.draw.rect(self.screen, SIDEBAR_SOFT, status_rect, border_radius=8)
        status = "Modelo cargado" if self.model is not None else "Modelo faltante"
        status_color = (126, 219, 171) if self.model is not None else (255, 178, 154)
        self.draw_text(status, (40, 628), self.font, status_color)
        self.draw_wrapped(
            f"{len(self.labels)} clases disponibles",
            pygame.Rect(40, 656, 176, 24),
            self.small,
            (217, 224, 229),
        )

        for button in self.buttons:
            self.draw_button(button)

    def draw_header(self) -> None:
        self.draw_text("Reconocimiento de animales", (296, 26), self.title)
        self.draw_text("CNN mejorada con MobileNetV2", (298, 60), self.small, MUTED)

        badge = pygame.Rect(1030, 28, 162, 34)
        badge_color = (230, 247, 240) if self.model is not None else (255, 239, 235)
        badge_text = "Operativo" if self.model is not None else "Sin modelo"
        badge_text_color = SUCCESS if self.model is not None else WARN
        pygame.draw.rect(self.screen, badge_color, badge, border_radius=17)
        self.draw_text(badge_text, (badge.x + 44, badge.y + 8), self.small, badge_text_color)

    def draw_preview_panel(self) -> None:
        rect = pygame.Rect(280, 94, 610, 482)
        if self.mode == "group" and self.batch_results:
            self.draw_panel(rect, "Resultados del grupo", "Clasificacion automatica de ejemplos")
            self.draw_group_table()
            return

        self.draw_panel(rect, "Imagen seleccionada", "Vista previa del ejemplo o archivo cargado")
        image_area = pygame.Rect(rect.x + 28, rect.y + 74, rect.width - 56, 338)
        pygame.draw.rect(self.screen, (249, 251, 252), image_area, border_radius=8)
        pygame.draw.rect(self.screen, LINE, image_area, 1, border_radius=8)

        if self.selected_preview is None:
            self.draw_wrapped(
                "Selecciona una imagen de la galeria inferior para iniciar.",
                pygame.Rect(image_area.x + 34, image_area.y + 140, image_area.width - 68, 70),
                self.font,
                MUTED,
            )
        else:
            self.screen.blit(self.selected_preview, self.selected_preview.get_rect(center=image_area.center))

        file_name = self.selected_path.name if self.selected_path else "Sin imagen seleccionada"
        if self.selected_path is None:
            path_label = "-"
        elif self.custom_image:
            path_label = "ejemplo general" if self.general_example else "imagen propia"
        else:
            path_label = readable_label(self.selected_path.parent.name)
        meta = pygame.Rect(rect.x + 28, rect.bottom - 52, rect.width - 56, 30)
        pygame.draw.rect(self.screen, SUBTLE, meta, border_radius=6)
        self.draw_text(file_name, (meta.x + 12, meta.y + 7), self.small, INK)
        self.draw_text(f"Clase esperada: {path_label}", (meta.right - 190, meta.y + 7), self.small, MUTED)

    def draw_result_panel(self) -> None:
        rect = pygame.Rect(910, 94, 306, 482)
        title = "Resultado individual" if self.mode == "single" else "Resumen del grupo"
        subtitle = (
            "ImageNet top 5" if self.result_source == "general" and self.mode == "single"
            else "Top probabilidades" if self.mode == "single"
            else "Primeras clasificaciones"
        )
        self.draw_panel(rect, title, subtitle)

        if self.mode == "group":
            self.draw_group_summary(rect)
            return

        if not self.predictions:
            self.draw_wrapped(
                "Pulsa Reconocer imagen para obtener una prediccion.",
                pygame.Rect(rect.x + 24, rect.y + 96, rect.width - 48, 80),
                self.font,
                MUTED,
            )
            return

        best_label, best_score = self.predictions[0]
        self.draw_text(best_label.capitalize(), (rect.x + 24, rect.y + 104), self.big_result, TEAL)
        self.draw_text(f"{best_score:.2f}% de confianza", (rect.x + 26, rect.y + 154), self.font, MUTED)

        y = rect.y + 218
        for label, score in self.predictions:
            self.draw_text(label.capitalize(), (rect.x + 24, y), self.font, INK)
            bar_rect = pygame.Rect(rect.x + 24, y + 28, rect.width - 90, 10)
            pygame.draw.rect(self.screen, SUBTLE, bar_rect, border_radius=5)
            pygame.draw.rect(
                self.screen,
                RUST,
                pygame.Rect(bar_rect.x, bar_rect.y, int(bar_rect.width * score / 100), bar_rect.height),
                border_radius=5,
            )
            self.draw_text(f"{score:.1f}%", (bar_rect.right + 10, y + 21), self.small, MUTED)
            y += 52 if self.result_source == "general" else 66
            if y > rect.bottom - 38:
                break

    def draw_group_summary(self, rect: pygame.Rect) -> None:
        if not self.batch_results:
            self.draw_wrapped(
                "Pulsa Procesar grupo para reconocer automaticamente los ejemplos de la galeria.",
                pygame.Rect(rect.x + 24, rect.y + 96, rect.width - 48, 100),
                self.font,
                MUTED,
            )
            return

        counts: dict[str, int] = {}
        for _, label, _ in self.batch_results:
            counts[label] = counts.get(label, 0) + 1

        self.draw_text(f"{len(self.batch_results)} imagenes", (rect.x + 24, rect.y + 96), self.big_result, TEAL)
        self.draw_text("clasificadas por el flujo visual", (rect.x + 26, rect.y + 146), self.small, MUTED)

        y = rect.y + 202
        for label, count in sorted(counts.items())[:6]:
            row = pygame.Rect(rect.x + 24, y, rect.width - 48, 34)
            pygame.draw.rect(self.screen, (248, 250, 251), row, border_radius=6)
            self.draw_text(label.capitalize(), (row.x + 10, row.y + 8), self.small, INK)
            self.draw_text(str(count), (row.right - 30, row.y + 8), self.small, MUTED)
            y += 42

    def draw_message_bar(self) -> None:
        rect = pygame.Rect(280, 590, 936, 30)
        color = WARN if "No " in self.message else MUTED
        pygame.draw.rect(self.screen, (250, 252, 253), rect, border_radius=6)
        pygame.draw.rect(self.screen, LINE, rect, 1, border_radius=6)
        self.draw_wrapped(self.message, pygame.Rect(rect.x + 12, rect.y + 7, rect.width - 24, 18), self.small, color)

    def draw_gallery(self) -> None:
        rect = pygame.Rect(280, 634, 936, 122)
        self.draw_panel(rect)
        header_rect = pygame.Rect(rect.x + 16, rect.y + 12, rect.width - 32, 34)
        pygame.draw.rect(self.screen, (249, 251, 252), header_rect, border_radius=6)
        self.draw_text("Ejemplos listos", (header_rect.x + 12, header_rect.y + 7), self.font, INK)
        self.draw_text(
            "Las primeras fotos usan el modelo entrenado; las extras usan Reconocer general.",
            (header_rect.x + 170, header_rect.y + 8),
            self.small,
            MUTED,
        )

        for item in self.gallery:
            selected = self.selected_path == item.path
            border = TEAL if selected else LINE
            pygame.draw.rect(self.screen, (249, 251, 252), item.rect, border_radius=6)
            self.screen.blit(item.thumbnail, item.rect.topleft)
            pygame.draw.rect(self.screen, border, item.rect, 3 if selected else 1, border_radius=6)
            label_color = TEAL_DARK if selected else MUTED
            label = self.tiny.render(item.label.capitalize(), True, label_color)
            self.screen.blit(label, label.get_rect(center=(item.rect.centerx, item.rect.bottom + 12)))

    def draw_group_table(self) -> None:
        if self.mode != "group" or not self.batch_results:
            return

        table = pygame.Rect(296, 168, 560, 332)
        pygame.draw.rect(self.screen, (255, 255, 255, 0), table)
        headers = ["Archivo", "Prediccion", "Confianza"]
        positions = [table.x, table.x + 270, table.x + 430]
        for header, x in zip(headers, positions):
            self.draw_text(header, (x, table.y), self.small, MUTED)

        y = table.y + 28
        for index, (file_name, label, score) in enumerate(self.batch_results[:9]):
            row = pygame.Rect(table.x - 8, y - 6, table.width, 32)
            if index % 2 == 0:
                pygame.draw.rect(self.screen, (249, 251, 252), row, border_radius=5)
            self.draw_text(file_name[:28], (positions[0], y), self.small, INK)
            self.draw_text(label.capitalize(), (positions[1], y), self.small, INK)
            self.draw_text(f"{score:.1f}%", (positions[2], y), self.small, MUTED)
            y += 34

    def draw(self) -> None:
        self.screen.fill(BG)
        self.draw_sidebar()
        self.draw_header()
        self.draw_preview_panel()
        self.draw_result_panel()
        self.draw_message_bar()
        self.draw_gallery()
        pygame.display.flip()

    def run(self) -> None:
        running = True
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                    for button in self.buttons:
                        if button.enabled and button.rect.collidepoint(event.pos):
                            running = self.handle_action(button.action)
                            break
                    else:
                        for item in self.gallery:
                            if item.rect.collidepoint(event.pos):
                                self.select_image(item.path)
                                break
            self.draw()
            self.clock.tick(FPS)

        pygame.quit()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="App visual en Pygame para reconocer animales.")
    parser.add_argument("--data-dir", type=Path, default=EXTENDED_REAL_DATA_DIR)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verifica recursos sin abrir una ventana interactiva.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.data_dir == REAL_DATA_DIR:
        prepare_real_animals(args.data_dir)
    elif args.data_dir == EXTENDED_REAL_DATA_DIR:
        prepare_extended_real_animals(args.data_dir, skip_downloads=True)
    labels = class_names(args.data_dir)

    if args.check:
        print(f"Dataset: {args.data_dir}")
        print(f"Clases: {', '.join(labels)}")
        print(f"Modelo: {args.model_path}")
        print(f"Modelo existe: {args.model_path.exists()}")
        return

    app = AnimalRecognizerApp(args.data_dir, args.model_path)
    try:
        app.run()
    except KeyboardInterrupt:
        pygame.quit()


if __name__ == "__main__":
    main()
