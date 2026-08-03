# Reconocimiento de Animales con Redes Neuronales

Proyecto de Inteligencia Artificial para reconocer animales en imagenes usando
una red neuronal convolucional propia, entrenada desde cero con fotografias
reales.

El proyecto incluye una app visual en Pygame, dataset organizado por clases,
modelo entrenado, metricas, matriz de confusion y capturas de funcionamiento.

## Animales entrenados

La CNN propia reconoce 5 clases:

- `caballo`
- `elefante`
- `gato`
- `leon`
- `perro`

Dataset usado:

```text
data/processed/real_animals_extended/
  caballo/    60 imagenes
  elefante/   60 imagenes
  gato/       60 imagenes
  leon/       60 imagenes
  perro/      60 imagenes
```

Total: 300 imagenes reales. El reconocimiento se realiza con la CNN propia del
proyecto.

## Capturas

### Pantalla principal

![Pantalla principal](docs/screenshots/01_app_inicio.png)

### Reconocimiento individual

![Reconocimiento individual](docs/screenshots/02_reconocimiento_individual.png)

### Procesamiento de grupo

![Procesamiento de grupo](docs/screenshots/03_procesamiento_grupo.png)

## Como funciona

1. Las imagenes estan separadas por carpetas. Cada carpeta representa una clase:
   caballo, elefante, gato, leon o perro.
2. `src/train.py` carga el dataset y lo divide automaticamente en entrenamiento
   y validacion.
3. `src/models.py` crea una CNN propia con capas `Conv2D`, `MaxPooling2D`,
   `Dropout` y `Dense`.
4. Durante el entrenamiento, la red aprende patrones visuales de las imagenes:
   bordes, colores, texturas y formas.
5. El mejor modelo se guarda en `models/cnn_animales_best.keras` y el modelo
   final se guarda en `models/cnn_animales_final.keras`.
6. La app de Pygame carga ese modelo y predice la clase de una imagen nueva.

Este flujo es el importante para el curso: preparar datos, entrenar una red
neuronal propia, evaluar resultados y usar el modelo en una aplicacion visual.

## Resultados actuales

Modelo principal:

```text
models/cnn_animales_final.keras
```

Metricas:

```text
reports/cnn_animales_metricas.json
```

Resultado obtenido:

```text
Accuracy de validacion: 85.00%
Clases: caballo, elefante, gato, leon, perro
```

El resultado es correcto para este proyecto porque la red fue entrenada por
nosotros desde cero.

## Instalacion

Recomendado: Python 3.10, 3.11, 3.12 o 3.13.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Si TensorFlow falla con tu version de Python, usa Python 3.13:

```bash
python3.13 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Ejecutar la app visual

```bash
source .venv/bin/activate
python -m src.pygame_app
```

La app abre una ventana de escritorio con:

- Galeria de ejemplos reales del dataset entrenado.
- Boton `Reconocer imagen` para clasificar una imagen individual.
- Boton `Procesar grupo` para clasificar varios ejemplos.
- Boton `Abrir imagen` para elegir una imagen propia. Soporta JPG, PNG, WEBP,
  TIFF, GIF y HEIC en macOS.

## Entrenar de nuevo

```bash
python -m src.train --model cnn --epochs 20
```

El comando usa por defecto:

```text
data/processed/real_animals_extended/
```

y guarda:

```text
models/cnn_animales_best.keras
models/cnn_animales_final.keras
reports/cnn_animales_metricas.json
reports/cnn_animales_curvas.png
reports/cnn_animales_matriz_confusion.png
```

## Evaluar el modelo

```bash
python -m src.evaluate
```

Esto genera:

```text
reports/classification_report.txt
reports/matriz_confusion.png
```

## Predecir desde terminal

```bash
python -m src.predict ruta/de/imagen.jpg
```

Ejemplo:

```bash
python -m src.predict data/processed/real_animals_extended/leon/leon_0000.jpg
```

## Preparar dataset

El dataset final ya esta incluido. Para reconstruirlo desde los recursos reales
incluidos o descargables:

```bash
python -m src.prepare_extended_real_animals --max-per-class 60 --skip-downloads --force
```

El script crea las cinco carpetas del dataset y aplica aumento de datos sobre
fotografias reales: espejo, recorte, rotacion leve, brillo, contraste y color.

## Estructura

```text
RECO/
  data/
    processed/
      real_animals_extended/    # dataset real de 5 clases
  docs/
    screenshots/                # capturas de la app
    informe_proyecto.md
    guia_dataset.md
    exposicion.md
  models/
    cnn_animales_best.keras
    cnn_animales_final.keras
  reports/
    cnn_animales_metricas.json
    cnn_animales_curvas.png
    cnn_animales_matriz_confusion.png
    classification_report.txt
    matriz_confusion.png
  src/
    train.py
    evaluate.py
    predict.py
    pygame_app.py
    models.py
    data.py
```

## Tecnologias

- Python
- TensorFlow / Keras
- Pygame
- Pillow
- NumPy
- scikit-learn
- Matplotlib / Seaborn

## Referencias

- TensorFlow: clasificacion de imagenes:
  https://www.tensorflow.org/tutorials/images/classification
- Keras: capas convolucionales:
  https://keras.io/api/layers/convolution_layers/
