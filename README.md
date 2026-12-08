# Clasificador de géneros musicales
Final de Programación III. Aplicación de escritorio con PySide6 para predecir el género de una canción a partir de nueve características de audio.

## Ejecutar en Windows
Abrí PowerShell en esta carpeta. La primera vez creá el entorno e instalá las dependencias con Python 3.14.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe app.py
```

En las siguientes ejecuciones alcanza con la última línea. El programa entrena con el CSV local antes de abrir la ventana.

## Cobertura del dataset
El CSV tiene 114.000 filas correspondientes a 89.741 identificadores de canción. La aplicación lee todos los géneros. Para una tarea de clasificación con una sola respuesta correcta, excluye los 16.299 identificadores con etiquetas de género diferentes y cuenta una sola vez los repetidos con la misma etiqueta.

Participan 73.442 canciones únicas. La separación estratificada de semilla fija reserva 58.753 para entrenamiento y 14.689 para prueba. Los 112 géneros utilizables están representados en ambos grupos. Las etiquetas originales songwriter y singer-songwriter quedan sin ejemplos inequívocos después de la limpieza.

## Demostración
1. Elegí un género real en el filtro de la primera pestaña o dejá «Todos los géneros». Seleccioná una canción y compará el género predicho con el del dataset.
2. Cambiá el tempo o la energía. Presioná «Predecir género» y después «Restaurar canción» para recuperar el ejemplo. El género real del perfil editado es desconocido.
3. Abrí la pestaña de evaluación. En la matriz, buscá el género real en la fila y el predicho en la columna. La diagonal cuenta aciertos y cada celda vacía representa cero casos. Desplazate horizontalmente para ver las demás columnas.

## Para defender el modelo
La tarea es clasificación supervisada. El objetivo es track_genre. Título y artista ayudan a encontrar canciones en la interfaz. La predicción utiliza danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence y tempo.

KNN compara canciones con perfiles de audio parecidos. StandardScaler estandariza cada atributo porque distancias en BPM, dB y escalas de 0 a 1 tienen magnitudes diferentes. Un Pipeline ajusta el escalador con los datos de entrenamiento de cada partición. Se elige el género por voto de los 15 vecinos, con mayor peso para los más cercanos.

GridSearchCV comparó 3, 7 y 15 vecinos con voto uniforme o ponderado por distancia, usando cinco particiones del entrenamiento. Para repetir esa búsqueda, ejecutá:

```powershell
.\.venv\Scripts\python.exe musicalgenre.py --ajustar
```

La aplicación usa la configuración seleccionada. Al iniciar, ajusta el modelo con el conjunto de entrenamiento completo y calcula la matriz con el conjunto reservado de prueba. La exactitud sobre el propio entrenamiento puede acercarse al 100 % porque cada canción puede encontrarse a sí misma a distancia cero. Para la defensa, usá la exactitud de prueba como medida de generalización.

La interfaz usa QMainWindow, widgets, layouts y QSS como en clase. Señales como clicked y currentIndexChanged actualizan la predicción y los selectores. El módulo musicalgenre.py se ocupa de los datos y el modelo. El módulo app.py se ocupa de la interfaz.

## Diseño de la interfaz
Todo el estilo está en `app.py`, en la constante `ESTILO` (QSS, el CSS de Qt), con una paleta definida arriba del archivo.

- Tema oscuro con un solo color de acento (coral) para lo importante: el género predicho, los números y el botón principal. El resto del texto va en gris claro para que no compita.
- Tarjetas (`QFrame#tarjeta`) que agrupan cada bloque. La pestaña de clasificación separa en dos columnas lo que el usuario cambia (canción y atributos) de lo que el modelo responde.
- Cada atributo tiene una barra (`QProgressBar`) que muestra su nivel de un vistazo y se actualiza con la señal `valueChanged`.
- El resultado se marca en verde si coincide con el dataset y en rojo si no. Se hace con una propiedad dinámica (`setProperty("estado", ...)`) que el QSS lee con `QLabel#veredicto[estado="acierto"]`.
- La matriz de confusión es un mapa de calor: la diagonal (aciertos) en verde y los errores en coral, más intensos cuanto mayor es la cantidad. Al pasar el mouse sobre una celda, un tooltip muestra el género real, el predicho y la cantidad.
- Mientras se entrena el modelo aparece una pantalla de carga (`QSplashScreen`), para que no parezca que el programa no responde.

## Resultado verificado
KNN logró 26,08 % de exactitud media durante la validación cruzada. Al evaluar las 14.689 canciones reservadas acertó 3.996 géneros (27,20 %). Los resultados de la edición anterior correspondían a una clasificación de solo cinco géneros.
En las mismas cinco particiones, el mejor árbol evaluado alcanzó 20,66 % y GaussianNB alcanzó 15,29 %. Por ese resultado se conservó KNN como único clasificador de la aplicación.
