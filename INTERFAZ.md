# Interfaz gráfica del clasificador de géneros musicales

Interfaz de escritorio para ver y usar los resultados del TP integrador
(`musicalgenre.py`): árbol de decisión ajustado con GridSearchCV y Naive Bayes
de comparación, sobre 4862 canciones de 5 géneros.

## Cómo se ejecuta

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python interfaz.py
```

Al abrir, el modelo se entrena solo (tarda unos segundos) y después se habilitan
las pestañas. El botón **Entrenar de nuevo** repite el proceso.

## Qué tiene cada pestaña

| Pestaña | Qué muestra | Qué se puede hacer |
|---|---|---|
| 1. Datos | Canciones por género y un boxplot de cada feature por género | Elegir la feature del boxplot, filtrar por género y buscar canciones o artistas |
| 2. Entrenamiento | Accuracy de validación cruzada, entrenamiento y prueba, el Naive Bayes, los hiperparámetros elegidos y la grilla probada | Ver las 10 mejores combinaciones de GridSearchCV |
| 3. Resultados | Matriz de confusión, precision, recall y f1 por género, importancia de cada feature | Cambiar la matriz entre árbol y Naive Bayes |
| 4. Árbol | Los primeros niveles del árbol entrenado | Elegir cuántos niveles ver (1 a 4) |
| 5. Predecir | El género predicho y la probabilidad de cada género | Cargar una canción del conjunto de prueba o mover los sliders para inventar una |

## Archivos

- `modelo.py`: la misma lógica del TP (limpieza, split, GridSearchCV, Naive Bayes),
  en funciones que devuelven los resultados en vez de imprimirlos.
- `interfaz.py`: la ventana en PySide6. Solo muestra lo que devuelve `modelo.py`
  y recibe lo que hace el usuario.
- `musicalgenre.py`: el TP original, sin cambios.

## Decisiones y por qué

**PySide6 (escritorio) en vez de Flask (web).** El TP es un análisis que corre en
una sola computadora, con un dataset local y sin usuarios. Una app de escritorio
no necesita servidor, rutas ni formularios HTML, y los gráficos de matplotlib se
meten directo en la ventana con `FigureCanvasQTAgg`. Es lo mismo que vimos en las
clases 8 y 9: `QMainWindow`, layouts, widgets, señales y slots, y QSS.

**Separar `modelo.py` de `interfaz.py`.** La interfaz no sabe cómo se entrena el
modelo, solo llama a `cargar_datos()`, `entrenar()` y `predecir()`. Así la parte de
Data Science se puede probar sola, y si mañana quiero una versión web con Flask,
reutilizo `modelo.py` sin tocarlo.

**Entrenar en un `QThread`.** GridSearchCV prueba 108 combinaciones con 5 folds
(540 árboles). Si eso corre en el hilo principal, el event loop de Qt no puede
redibujar la ventana y parece colgada. El `Entrenador` corre en otro hilo y avisa
con la señal `terminado`, que está conectada al slot `mostrar_resultados`.

**Pestañas en el orden del proceso de ML.** Datos, entrenamiento, resultados,
modelo y uso. Quien mira la app sigue el mismo camino que el TP, y cada pestaña
responde una pregunta: qué datos hay, cómo se eligió el modelo, qué tan bien
anda, cómo decide y qué predice.

**Mostrar entrenamiento, validación y prueba juntos.** Es la forma más rápida de
ver si hay overfitting: 91,5 % en entrenamiento contra 85,2 % en prueba es una
diferencia chica, y la validación cruzada (85,9 %) coincide con la prueba.

**Matriz de confusión en vez de solo accuracy.** El accuracy dice cuánto acierta,
la matriz dice en qué se confunde: classical con tango (32 casos) y techno con
heavy-metal y reggaeton. Tiene sentido musical: son géneros con valores parecidos
de acousticness o de energía.

**Naive Bayes como comparación.** Es un modelo base sin hiperparámetros que
ajustar. Si el árbol no le ganara, GridSearchCV no estaría aportando nada.

**Predicción interactiva con sliders y spinbox sincronizados.** El slider sirve
para explorar rápido y el spinbox para poner un valor exacto. Cada cambio emite
`valueChanged` y se vuelve a predecir, así se ve qué feature hace cambiar el
género. Cargar una canción real del conjunto de prueba muestra si el modelo
acertó o no.

**Un color fijo por género.** El mismo color en el conteo, el boxplot y la
predicción, para no tener que leer la leyenda cada vez.

**Estilos con QSS.** Fondo claro, tarjetas blancas y un solo color de acento para
los números importantes, igual que una hoja de estilos CSS pero para Qt.
