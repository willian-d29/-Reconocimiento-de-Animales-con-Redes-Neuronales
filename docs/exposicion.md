# Guion corto para exposicion

Buenos dias. Mi proyecto se llama reconocimiento de animales usando redes
neuronales convolucionales.

El problema consiste en recibir una imagen y clasificar que animal aparece en
ella. Para esto use un dataset real ampliado con cinco animales: caballo,
elefante, gato, leon y perro.

Primero implemente una CNN basica. Esta red aprende caracteristicas visuales
como bordes, formas y texturas. Luego mejore el proyecto usando transfer
learning con MobileNetV2, que es una red preentrenada. Esto permite obtener mejor
rendimiento porque el modelo ya tiene conocimiento visual aprendido previamente.

Las mejoras realizadas fueron: aumento de datos, early stopping, guardado del
mejor modelo, matriz de confusion y un script para predecir imagenes nuevas.
Tambien se agrego una interfaz visual en Pygame que permite seleccionar
imagenes de ejemplo, reconocer una imagen individual y reconocer un grupo de
imagenes.

Ademas, la interfaz incluye un modo general basado en MobileNetV2 preentrenado
en ImageNet. Ese modo permite probar fotos reales de otros animales, como
aguila, tortuga y tiburon, mostrando las predicciones mas probables.

La matriz de confusion sirve para ver en que animales se equivoca mas el modelo.
Las graficas de accuracy y loss permiten observar si el entrenamiento fue
correcto o si hubo sobreentrenamiento.

En conclusion, el proyecto demuestra que las redes neuronales convolucionales
pueden reconocer animales en imagenes y que transfer learning mejora el
rendimiento frente a una CNN entrenada desde cero.
