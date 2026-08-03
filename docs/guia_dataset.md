# Guia para usar el dataset

## Que animales reconoce

El modelo entrenado del proyecto reconoce:

- caballo
- elefante
- gato
- leon
- perro

La app de Pygame muestra ejemplos reales de esas mismas clases. El proyecto se
limita al modelo entrenado por nosotros.

## Dataset real por defecto

El dataset principal esta en:

```text
data/processed/real_animals_extended/
  caballo/
  elefante/
  gato/
  leon/
  perro/
```

Cada carpeta contiene 60 imagenes, para un total de 300 imagenes reales.

## Preparar el dataset

El dataset final ya viene incluido en el repositorio. Si se quiere reconstruir:

```bash
python -m src.prepare_extended_real_animals --max-per-class 60 --skip-downloads --force
```

El script organiza las imagenes por carpetas y aplica aumento de datos sobre
fotografias reales. Las transformaciones usadas son:

- Recorte.
- Espejo horizontal.
- Rotacion leve.
- Ajuste de brillo.
- Ajuste de contraste.
- Ajuste de color.

## Por que se divide el dataset

El entrenamiento usa automaticamente:

- 80% para entrenamiento.
- 20% para validacion.

La parte de entrenamiento sirve para que la red aprenda. La parte de validacion
sirve para medir si el modelo funciona con imagenes que no vio durante el
entrenamiento.

## Como entrenar con este dataset

```bash
python -m src.train --model cnn --epochs 20
```

El modelo guardado queda en:

```text
models/cnn_animales_final.keras
```

## Como probar una imagen

Desde terminal:

```bash
python -m src.predict data/processed/real_animals_extended/perro/perro_0000.jpg
```

Desde la app visual:

```bash
python -m src.pygame_app
```
