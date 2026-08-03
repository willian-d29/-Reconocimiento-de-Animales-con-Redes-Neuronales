# Guion corto para exposicion

Buenos dias. Mi proyecto se llama reconocimiento de animales usando redes
neuronales convolucionales.

El problema consiste en recibir una imagen y clasificar que animal aparece en
ella. Para esto use un dataset real con cinco animales: caballo, elefante, gato,
leon y perro.

El modelo fue construido como una CNN propia. Esto significa que la red aprende
desde cero a partir de las imagenes del dataset.

La CNN usa capas convolucionales para aprender patrones visuales como bordes,
formas, colores y texturas. Despues, una capa final con `softmax` calcula la
probabilidad de cada animal.

Las mejoras realizadas fueron: uso de fotografias reales, aumento de datos,
early stopping, guardado del mejor modelo, matriz de confusion y un script para
predecir imagenes nuevas.

Tambien se agrego una interfaz visual en Pygame. La app permite seleccionar una
imagen de ejemplo, abrir una imagen propia, reconocer una imagen individual y
procesar un grupo de ejemplos.

La matriz de confusion sirve para ver en que animales se equivoca mas el modelo.
Las graficas de accuracy y loss permiten observar si el entrenamiento fue
correcto o si hubo sobreentrenamiento.

En conclusion, el proyecto demuestra el proceso completo de IA: preparar datos,
entrenar una red neuronal propia, evaluar resultados y usar el modelo en una
aplicacion visual.
