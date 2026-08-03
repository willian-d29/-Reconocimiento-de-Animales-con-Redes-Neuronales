# Informe del Proyecto

## Titulo

Reconocimiento de animales usando una red neuronal convolucional propia.

## Problema

El reconocimiento de animales en imagenes es una tarea de vision por
computadora. El objetivo es que un sistema de inteligencia artificial reciba una
imagen y clasifique que animal aparece en ella.

## Objetivo general

Desarrollar y entrenar desde cero un modelo de red neuronal capaz de clasificar
imagenes de animales reales.

## Objetivos especificos

- Organizar un dataset real por clases.
- Implementar una CNN propia entrenada desde cero.
- Entrenar el modelo con TensorFlow/Keras.
- Evaluar el rendimiento con accuracy, graficas y matriz de confusion.
- Crear una interfaz visual en Pygame para probar el modelo.

## Algoritmo utilizado

Se utilizaron redes neuronales convolucionales, conocidas como CNN. Estas redes
son adecuadas para imagenes porque aprenden caracteristicas visuales por etapas:
primero patrones simples como bordes y colores, y luego combinaciones mas
complejas como formas y texturas.

El modelo del proyecto fue construido por nosotros en `src/models.py` y fue
entrenado desde cero con el dataset del proyecto.

## Codigo fuente base

Como referencia se uso la documentacion oficial de TensorFlow/Keras sobre
clasificacion de imagenes y capas convolucionales:

- https://www.tensorflow.org/tutorials/images/classification
- https://keras.io/api/layers/convolution_layers/

## Dataset

El proyecto usa un dataset real ampliado con cinco clases:

- caballo
- elefante
- gato
- leon
- perro

Cada clase tiene 60 imagenes, para un total de 300 imagenes. Las imagenes estan
organizadas en:

```text
data/processed/real_animals_extended/
```

La division entre entrenamiento y validacion se hace automaticamente con
`image_dataset_from_directory`.

## Modelo

La CNN propia tiene esta idea general:

- Capa de entrada para imagenes de 224x224 pixeles.
- Aumento de datos para variar las imagenes durante el entrenamiento.
- Reescalado de pixeles de 0-255 a 0-1.
- Bloques convolucionales con `Conv2D`, `MaxPooling2D` y `Dropout`.
- Capa densa final con activacion `softmax` para elegir una de las 5 clases.

## Mejoras realizadas

### 1. Dataset real

Se dejo un dataset basado en fotografias reales de animales.

### 2. Modelo propio

Se dejo un unico flujo de reconocimiento: la CNN propia entrenada desde cero.

### 3. Aumento de datos

Se agregaron transformaciones aleatorias:

- Volteo horizontal.
- Rotacion leve.
- Zoom.
- Cambio de contraste.

Esto ayuda a que el modelo no memorice exactamente las mismas imagenes.

### 4. Early stopping

Se agrego `EarlyStopping` para detener el entrenamiento cuando la precision de
validacion deja de mejorar.

### 5. Guardado del mejor modelo

Se agrego `ModelCheckpoint` para guardar automaticamente el mejor modelo durante
el entrenamiento.

### 6. Evaluacion visual

Se generan graficas de accuracy, loss y matriz de confusion para analizar el
comportamiento del modelo.

### 7. Interfaz visual

Se agrego una app en Pygame con seleccion de imagen, reconocimiento individual,
procesamiento de grupo y carga de imagen propia.

## Como ejecutar

Instalar dependencias:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Entrenar:

```bash
python -m src.train --model cnn --epochs 20
```

Evaluar:

```bash
python -m src.evaluate
```

Predecir una imagen:

```bash
python -m src.predict imagen.jpg
```

Abrir la interfaz visual:

```bash
python -m src.pygame_app
```

## Resultados

Los resultados principales se guardan en:

- `models/cnn_animales_final.keras`
- `reports/cnn_animales_metricas.json`
- `reports/cnn_animales_curvas.png`
- `reports/cnn_animales_matriz_confusion.png`
- `reports/classification_report.txt`
- `reports/matriz_confusion.png`

Resultado actual:

```text
Accuracy de validacion: 85.00%
```

## Conclusion

El proyecto demuestra el flujo completo de un sistema de IA: preparar datos,
construir una red neuronal, entrenarla, evaluarla y usarla en una aplicacion
visual. La decision principal fue usar una CNN propia para que el proceso sea
mas adecuado para un curso de Inteligencia Artificial.
