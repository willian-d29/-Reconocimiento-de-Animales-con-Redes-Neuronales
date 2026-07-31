# Guia para usar el dataset

## Que animales reconoce ahora

El proyecto tiene dos formas de reconocimiento:

- Modelo entrenado propio: reconoce `caballo`, `elefante`, `gato`, `leon` y `perro` usando fotos reales.
- Reconocimiento general en Pygame: reconoce muchas especies reales con
  MobileNetV2 preentrenado en ImageNet y muestra el top 5 de predicciones.

El modelo propio es el que se entrena, evalua y reporta con matriz de confusion.
El modo general sirve para probar imagenes reales de animales extra que no esten
en esas 5 clases.

Ejemplos que puede reconocer el modo general: perro, gato, leon, tigre,
leopardo, caballo, cebra, vaca, oveja, cabra, elefante, oso, lobo, zorro,
conejo, ardilla, rana, tortuga, serpiente, cocodrilo, pinguino, pato, aguila,
buho, loro, tiburon, pez, cangrejo, mariposa, abeja, arana y escorpion.

La app de Pygame incluye una galeria inferior con ejemplos reales para probar:
gato, perro, elefante, leon, caballo, aguila, tortuga y tiburon. Los ejemplos
generales se guardan en:

```text
data/processed/general_examples/
```

Para volver a descargarlos:

```bash
python -m src.prepare_general_examples
```

## Dataset real ampliado por defecto

El dataset recomendado para que funcione con fotos reales sin Kaggle es:

```bash
python -m src.prepare_extended_real_animals --max-per-class 60 --skip-downloads
```

Esto crea:

```text
data/processed/real_animals_extended/
  caballo/
  elefante/
  gato/
  leon/
  perro/
```

Estas carpetas contienen fotos reales y aumentos de datos hechos sobre fotos
reales. Con este dataset el modelo propio reconoce cinco clases.

## Dataset automatico con CIFAR-10

El proyecto puede funcionar sin Kaggle usando CIFAR-10 filtrado solo a animales.
Para prepararlo:

```bash
python -m src.prepare_cifar_animals
```

Esto crea la carpeta:

```text
data/processed/cifar_animals/
  bird/
  cat/
  deer/
  dog/
  frog/
  horse/
```

Estas clases equivalen a ave, gato, venado, perro, rana y caballo.

Para entrenar un modelo aparte con CIFAR-10 sin reemplazar el modelo de
gato/perro:

```bash
python -m src.train --model transfer --epochs 5 --data-dir data/processed/cifar_animals --output-prefix transfer_cifar
python -m src.pygame_app --data-dir data/processed/cifar_animals --model-path models/transfer_cifar_final.keras
```

Nota: CIFAR-10 usa fotos reales, pero son imagenes pequenas de 32x32 pixeles.
Sirve para ampliar clases rapidamente, aunque no se ve tan profesional como un
dataset grande de Kaggle.

## Dataset recomendado para version completa

Usar Animals-10:

https://www.kaggle.com/datasets/alessiocorrado99/animals10

Este dataset contiene imagenes de 10 categorias de animales. Las clases suelen
venir con nombres en italiano:

| Carpeta | Animal en espanol |
| --- | --- |
| cane | perro |
| cavallo | caballo |
| elefante | elefante |
| farfalla | mariposa |
| gallina | gallina |
| gatto | gato |
| mucca | vaca |
| pecora | oveja |
| ragno | arana |
| scoiattolo | ardilla |

## Organizacion esperada

El proyecto espera esta estructura:

```text
data/raw/animals10/
  cane/
  cavallo/
  elefante/
  farfalla/
  gallina/
  gatto/
  mucca/
  pecora/
  ragno/
  scoiattolo/
```

Cada carpeta debe contener imagenes del animal correspondiente.

## Por que se divide el dataset

El script usa automaticamente:

- 80% para entrenamiento.
- 20% para validacion.

Esto permite entrenar el modelo con una parte de las imagenes y medir su
rendimiento con imagenes que no vio durante el entrenamiento.
