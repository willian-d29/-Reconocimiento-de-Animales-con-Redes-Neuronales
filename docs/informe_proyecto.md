# Informe del Proyecto

## Titulo

Reconocimiento de animales usando redes neuronales convolucionales y transfer
learning.

## Problema

El reconocimiento de animales en imagenes es una tarea de vision por computadora.
El objetivo es que un sistema de inteligencia artificial reciba una imagen y
clasifique que animal aparece en ella.

## Objetivo general

Desarrollar un modelo de red neuronal capaz de clasificar imagenes de animales.

## Objetivos especificos

- Usar un dataset de imagenes de animales.
- Implementar una CNN basica como modelo inicial.
- Mejorar el modelo usando transfer learning.
- Evaluar el rendimiento con accuracy, graficas y matriz de confusion.
- Crear una funcion de prediccion para imagenes nuevas.

## Algoritmo utilizado

Se utilizaron redes neuronales convolucionales (CNN), que son redes especializadas
en imagenes. Estas redes aprenden caracteristicas visuales como bordes, formas,
texturas y patrones.

El modelo mejorado usa MobileNetV2, una red neuronal ya entrenada con ImageNet.
Esta tecnica se llama transfer learning, porque se transfiere conocimiento de un
modelo entrenado previamente a una nueva tarea.

## Codigo fuente base

Como referencia se uso la documentacion oficial de TensorFlow/Keras sobre
clasificacion de imagenes y transfer learning:

- https://www.tensorflow.org/tutorials/images/transfer_learning
- https://keras.io/guides/transfer_learning/

## Dataset

El proyecto usa un dataset real ampliado con cinco clases: caballo, elefante,
gato, leon y perro. Esta opcion permite entrenar y probar el modelo con
fotografias reales sin configurar Kaggle.

Como ampliacion, se puede usar CIFAR-10 filtrado solo a animales. Esta opcion se
descarga automaticamente desde Keras y permite trabajar con imagenes reales sin
configurar Kaggle. Las clases usadas son ave, gato, venado, perro, rana y
caballo.

Para una version mas completa, se recomienda Animals-10 de Kaggle:

https://www.kaggle.com/datasets/alessiocorrado99/animals10

Animals-10 contiene imagenes de animales como perro, gato, caballo, mariposa,
gallina, vaca, oveja, elefante, arana y ardilla.

## Mejoras realizadas

### 1. Modelo base y modelo mejorado

Se implemento una CNN basica para tener un punto de comparacion. Luego se agrego
un modelo mejorado usando MobileNetV2 con transfer learning.

### 2. Aumento de datos

Se agregaron transformaciones aleatorias a las imagenes:

- Volteo horizontal.
- Rotacion.
- Zoom.
- Cambio de contraste.

Esto ayuda a que el modelo generalice mejor y no memorice solamente las imagenes
de entrenamiento.

### 3. Early stopping

Se agrego EarlyStopping para detener el entrenamiento cuando la precision de
validacion deja de mejorar. Esto ayuda a evitar sobreentrenamiento.

### 4. Guardado del mejor modelo

Se agrego ModelCheckpoint para guardar automaticamente el mejor modelo encontrado
durante el entrenamiento.

### 5. Evaluacion visual

Se agregaron graficas de accuracy, loss y una matriz de confusion. Esto permite
analizar en que clases el modelo acierta y en cuales se equivoca.

### 6. Prediccion de imagenes nuevas

Se agrego un script que permite cargar una imagen nueva y obtener el animal
predicho con su porcentaje de confianza.

## Como ejecutar

Instalar dependencias:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Nota: para evitar problemas de compatibilidad con TensorFlow se recomienda usar
Python 3.10, 3.11, 3.12 o 3.13.

Entrenar modelo base:

```bash
python -m src.train --model baseline --epochs 12
```

Entrenar modelo mejorado:

```bash
python -m src.train --model transfer --epochs 12
```

Los comandos anteriores usan el dataset real ampliado. Para usar CIFAR-10
filtrado:

```bash
python -m src.train --model transfer --epochs 12 --data-dir data/processed/cifar_animals
```

Para usar Animals-10:

```bash
python -m src.train --model transfer --epochs 12 --data-dir data/raw/animals10
```

Evaluar:

```bash
python -m src.evaluate
```

Predecir:

```bash
python -m src.predict imagen.jpg
```

Abrir interfaz visual en Pygame:

```bash
python -m src.pygame_app
```

La interfaz permite seleccionar ejemplos ya incluidos, reconocer una imagen,
reconocer un grupo de imagenes y abrir una imagen propia.

## Resultados

Los resultados se guardan en la carpeta `reports/`. Al finalizar el entrenamiento
se generan metricas en formato JSON, graficas de entrenamiento y matriz de
confusion.

El entrenamiento real actual guarda los resultados principales en:

- `reports/transfer_extended_metricas.json`
- `reports/transfer_extended_curvas.png`
- `reports/transfer_extended_matriz_confusion.png`

## Conclusion

El proyecto permite reconocer animales usando redes neuronales. La mejora mas
importante fue aplicar transfer learning con MobileNetV2, ya que permite usar una
red previamente entrenada para extraer caracteristicas visuales. Ademas, el
aumento de datos, early stopping y matriz de confusion hacen que el sistema sea
mas robusto y mas facil de evaluar.
