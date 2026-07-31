# Reconocimiento de Animales con Redes Neuronales

Proyecto de Inteligencia Artificial para reconocer animales en imagenes usando
redes neuronales convolucionales y transfer learning con MobileNetV2.

El proyecto incluye una app visual en Pygame, un dataset real ampliado, modelo
entrenado, metricas, matriz de confusion y capturas de funcionamiento.

## Animales Entrenados

El modelo principal fue entrenado con 5 clases reales:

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

Total: 300 imagenes. Las clases nuevas usan fotografias reales como base y
aumento de datos sobre esas fotografias. No se usan caricaturas.

## Capturas

### Pantalla Principal

![Pantalla principal](docs/screenshots/01_app_inicio.png)

### Reconocimiento con el Modelo Entrenado

![Reconocimiento entrenado](docs/screenshots/02_reconocimiento_entrenado.png)

### Reconocimiento General con ImageNet

![Reconocimiento general](docs/screenshots/03_reconocimiento_general.png)

### Procesamiento de Grupo

![Procesamiento de grupo](docs/screenshots/04_procesamiento_grupo.png)

## Como Funciona

El sistema tiene dos modos:

1. `Reconocer imagen`: usa el modelo entrenado del proyecto. Reconoce las 5
   clases del dataset: caballo, elefante, gato, leon y perro.
2. `Reconocer general`: usa MobileNetV2 preentrenado en ImageNet. Sirve para
   probar animales extra que no pertenecen al dataset entrenado, por ejemplo
   aguila, tiburon o tortuga.

La mejora principal frente a una CNN simple es el uso de transfer learning:
MobileNetV2 ya aprendio caracteristicas visuales generales, y el proyecto ajusta
una nueva salida para clasificar los animales del dataset.

## Resultados

Modelo principal:

```text
models/transfer_extended_final.keras
```

Metricas:

```text
reports/transfer_extended_metricas.json
```

Resultado obtenido:

```text
Accuracy de validacion: 98.33%
Clases: caballo, elefante, gato, leon, perro
```

Ejemplos de prediccion:

```text
caballo  -> 89.09%
elefante -> 91.88%
gato     -> 44.22%
leon     -> 88.40%
perro    -> 77.52%
```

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

## Ejecutar la App Visual

```bash
source .venv/bin/activate
python -m src.pygame_app
```

La app abre una ventana de escritorio con:

- Galeria de imagenes reales.
- Boton `Reconocer imagen` para el modelo entrenado.
- Boton `Reconocer general` para animales extra con ImageNet.
- Boton `Procesar grupo` para clasificar varios ejemplos.
- Boton `Abrir imagen` para elegir una imagen propia.

## Predecir Desde Terminal

```bash
python -m src.predict ruta/de/imagen.jpg
```

Ejemplo:

```bash
python -m src.predict data/processed/real_animals_extended/leon/leon_0000.jpg
```

## Evaluar el Modelo

```bash
python -m src.evaluate
```

Esto genera:

```text
reports/classification_report.txt
reports/matriz_confusion.png
```

## Entrenar de Nuevo

```bash
python -m src.train --model transfer --epochs 8
```

El comando usa por defecto:

```text
data/processed/real_animals_extended/
```

y guarda:

```text
models/transfer_extended_final.keras
reports/transfer_extended_metricas.json
reports/transfer_extended_curvas.png
reports/transfer_extended_matriz_confusion.png
```

## Preparar Dataset Ampliado

El dataset final ya esta incluido. Para reconstruirlo:

```bash
python -m src.prepare_extended_real_animals --max-per-class 60 --skip-downloads --force
```

El script usa:

- Fotos reales de gato/perro desde el dataset real base.
- Fotos reales locales descargadas para caballo, leon y elefante.
- Aumento de datos sobre fotos reales: recorte, espejo, rotacion leve, brillo,
  contraste y color.

## Estructura

```text
RECO/
  data/
    processed/
      real_animals_extended/    # dataset real de 5 clases
      general_examples/         # ejemplos extra para ImageNet
  docs/
    screenshots/                # capturas de la app
    informe_proyecto.md
    guia_dataset.md
    exposicion.md
  models/
    transfer_extended_final.keras
  reports/
    transfer_extended_metricas.json
    transfer_extended_curvas.png
    transfer_extended_matriz_confusion.png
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
- MobileNetV2
- Pygame
- Pillow
- NumPy
- scikit-learn
- Matplotlib / Seaborn

## Referencias

- TensorFlow Transfer Learning:
  https://www.tensorflow.org/tutorials/images/transfer_learning
- Keras Transfer Learning:
  https://keras.io/guides/transfer_learning/
- MobileNetV2:
  https://keras.io/api/applications/mobilenet/
