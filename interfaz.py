"""Interfaz gráfica del TP: clasificación de géneros musicales.

Ejecutar (desde la carpeta del proyecto, con el .venv activado):
    pip install -r requirements.txt
    python interfaz.py

Está hecha con PySide6 (Qt), como en las clases 8 y 9: QMainWindow, layouts,
widgets, señales y slots, y estilos con QSS. Los gráficos son de matplotlib
dentro de la ventana (FigureCanvasQTAgg). La lógica del modelo está en
modelo.py; este archivo solo muestra resultados y recibe lo que hace el usuario.
"""
import sys

import matplotlib
import matplotlib.ticker

matplotlib.use("QtAgg")
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
from matplotlib.figure import Figure
from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPushButton,
    QRadioButton,
    QSlider,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)
from sklearn.tree import plot_tree

import modelo

# Letra chica para que los gráficos entren bien dentro de la ventana.
matplotlib.rcParams.update({"font.size": 9, "axes.titlesize": 11})

# Un color fijo por género, el mismo en todos los gráficos.
COLORES = {
    "classical": "#4C78A8",
    "heavy-metal": "#E45756",
    "reggaeton": "#F2A541",
    "tango": "#8E6CBF",
    "techno": "#2BA59A",
}

# Rango de cada feature para los controles del formulario de predicción.
RANGOS = {
    "danceability": (0.0, 1.0, 0.01),
    "energy": (0.0, 1.0, 0.01),
    "loudness": (-50.0, 5.0, 0.1),
    "speechiness": (0.0, 1.0, 0.01),
    "acousticness": (0.0, 1.0, 0.01),
    "instrumentalness": (0.0, 1.0, 0.01),
    "liveness": (0.0, 1.0, 0.01),
    "valence": (0.0, 1.0, 0.01),
    "tempo": (0.0, 250.0, 1.0),
}

ESTILO = """
QMainWindow { background: #f6f7f9; }
QWidget { color: #1d2433; font-size: 14px; }
QLabel, QRadioButton { background: transparent; }
QLabel#titulo { font-size: 22px; font-weight: 700; }
QLabel#subtitulo, QLabel#ayuda { color: #5b6475; }
QLabel#estado { color: #5b6475; padding: 4px 0; }
QTabWidget::pane { border: 1px solid #d7dbe3; border-radius: 6px; background: white; }
QTabBar::tab { padding: 8px 18px; margin-right: 2px; border: 1px solid #d7dbe3;
               border-bottom: none; border-top-left-radius: 6px; border-top-right-radius: 6px;
               background: #eceff4; }
QTabBar::tab:selected { background: white; font-weight: 600; }
QTabBar::tab:disabled { color: #a0a7b4; }
QGroupBox { background: white; border: 1px solid #d7dbe3; border-radius: 6px;
            margin-top: 14px; padding: 12px 10px 10px 10px; font-weight: 600; }
QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; }
QPushButton { background: #2f5bd3; color: white; border: none; border-radius: 6px;
              padding: 8px 16px; font-weight: 600; }
QPushButton:hover { background: #2549ad; }
QPushButton:disabled { background: #a9b6d9; }
QPushButton#secundario { background: white; color: #2f5bd3; border: 1px solid #2f5bd3; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox { background: white; padding: 5px;
              border: 1px solid #c5cbd6; border-radius: 5px; }
QTableWidget { background: white; gridline-color: #e3e6ec; border: 1px solid #d7dbe3; }
QHeaderView::section { background: #eceff4; padding: 6px; border: none; font-weight: 600; }
QFrame#tarjeta { background: white; border: 1px solid #d7dbe3; border-radius: 8px; }
QLabel#valor { font-size: 26px; font-weight: 700; color: #2f5bd3; }
QLabel#prediccion { font-size: 26px; font-weight: 700; }
"""


class Grafico(FigureCanvasQTAgg):
    """Un lienzo de matplotlib que se puede poner en cualquier layout de Qt."""

    def __init__(self, ancho=5, alto=4):
        self.figura = Figure(figsize=(ancho, alto), dpi=100, tight_layout=True)
        super().__init__(self.figura)

    def limpiar(self):
        self.figura.clear()
        return self.figura.add_subplot(111)


class Entrenador(QObject):
    """Entrena el modelo en un hilo aparte para que la ventana no se congele.

    GridSearchCV prueba 108 combinaciones con 5 folds y tarda unos segundos.
    Si corriera en el hilo de la interfaz, el event loop de Qt se bloquearía.
    """

    terminado = Signal(dict)
    error = Signal(str)

    def __init__(self, df):
        super().__init__()
        self.df = df

    def ejecutar(self):
        try:
            self.terminado.emit(modelo.entrenar(self.df))
        except Exception as e:  # se muestra en la barra de estado
            self.error.emit(str(e))


def tarjeta(titulo, ayuda=""):
    """Recuadro con un número grande (accuracy) y una explicación corta."""
    marco = QFrame()
    marco.setObjectName("tarjeta")
    layout = QVBoxLayout(marco)
    lbl_titulo = QLabel(titulo)
    lbl_valor = QLabel("…")
    lbl_valor.setObjectName("valor")
    lbl_ayuda = QLabel(ayuda)
    lbl_ayuda.setObjectName("ayuda")
    lbl_ayuda.setWordWrap(True)
    layout.addWidget(lbl_titulo)
    layout.addWidget(lbl_valor)
    layout.addWidget(lbl_ayuda)
    return marco, lbl_valor


class VentanaPrincipal(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Clasificador de géneros musicales")
        self.resize(1200, 780)

        self.df = modelo.cargar_datos()
        self.r = None  # resultados del entrenamiento

        central = QWidget()
        principal = QVBoxLayout(central)

        # Encabezado: título, estado y botón para volver a entrenar.
        encabezado = QHBoxLayout()
        textos = QVBoxLayout()
        titulo = QLabel("Clasificador de géneros musicales")
        titulo.setObjectName("titulo")
        subtitulo = QLabel(
            f"{len(self.df)} canciones de Spotify · 5 géneros · "
            "árbol de decisión con GridSearchCV y Naive Bayes de comparación"
        )
        subtitulo.setObjectName("subtitulo")
        textos.addWidget(titulo)
        textos.addWidget(subtitulo)
        encabezado.addLayout(textos, 1)
        self.btn_entrenar = QPushButton("Entrenar de nuevo")
        self.btn_entrenar.clicked.connect(self.entrenar)
        encabezado.addWidget(self.btn_entrenar)
        principal.addLayout(encabezado)

        self.lbl_estado = QLabel()
        self.lbl_estado.setObjectName("estado")
        principal.addWidget(self.lbl_estado)

        self.tabs = QTabWidget()
        self.tabs.addTab(self.crear_tab_datos(), "1. Datos")
        self.tabs.addTab(self.crear_tab_entrenamiento(), "2. Entrenamiento")
        self.tabs.addTab(self.crear_tab_resultados(), "3. Resultados")
        self.tabs.addTab(self.crear_tab_arbol(), "4. Árbol")
        self.tabs.addTab(self.crear_tab_prediccion(), "5. Predecir")
        principal.addWidget(self.tabs, 1)

        self.setCentralWidget(central)
        self.dibujar_datos()
        self.entrenar()

    # ------------------------------------------------------------ pestaña 1
    def crear_tab_datos(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)

        izquierda = QVBoxLayout()
        caja_conteo = QGroupBox("Canciones por género (después de limpiar)")
        v = QVBoxLayout(caja_conteo)
        self.graf_conteo = Grafico(4.5, 3)
        v.addWidget(self.graf_conteo)
        izquierda.addWidget(caja_conteo)

        caja_feature = QGroupBox("Cómo se distribuye cada feature por género")
        v = QVBoxLayout(caja_feature)
        self.combo_feature = QComboBox()
        for f in modelo.FEATURES:
            self.combo_feature.addItem(f"{f}: {modelo.DESCRIPCION[f]}", f)
        self.combo_feature.currentIndexChanged.connect(self.dibujar_feature)
        v.addWidget(self.combo_feature)
        self.graf_feature = Grafico(4.5, 3.2)
        v.addWidget(self.graf_feature)
        izquierda.addWidget(caja_feature)
        layout.addLayout(izquierda, 1)

        caja_tabla = QGroupBox("Explorar canciones")
        v = QVBoxLayout(caja_tabla)
        filtros = QHBoxLayout()
        self.combo_genero = QComboBox()
        self.combo_genero.addItem("Todos los géneros", "")
        for g in sorted(modelo.GENEROS):
            self.combo_genero.addItem(g, g)
        self.txt_buscar = QLineEdit()
        self.txt_buscar.setPlaceholderText("Buscar por canción o artista")
        filtros.addWidget(self.combo_genero)
        filtros.addWidget(self.txt_buscar, 1)
        v.addLayout(filtros)
        self.tabla_canciones = QTableWidget()
        self.tabla_canciones.setEditTriggers(QTableWidget.NoEditTriggers)
        v.addWidget(self.tabla_canciones)
        self.lbl_filas = QLabel()
        self.lbl_filas.setObjectName("ayuda")
        v.addWidget(self.lbl_filas)
        layout.addWidget(caja_tabla, 1)

        # Señales: cada cambio en un filtro vuelve a llenar la tabla.
        self.combo_genero.currentIndexChanged.connect(self.filtrar_canciones)
        self.txt_buscar.textChanged.connect(self.filtrar_canciones)
        return tab

    def dibujar_datos(self):
        conteo = self.df["track_genre"].value_counts().sort_index()
        ax = self.graf_conteo.limpiar()
        ax.bar(conteo.index, conteo.values, color=[COLORES[g] for g in conteo.index])
        for i, n in enumerate(conteo.values):
            ax.text(i, n + 10, str(n), ha="center", fontsize=9)
        ax.set_ylabel("Canciones")
        ax.spines[["top", "right"]].set_visible(False)
        self.graf_conteo.draw()
        self.dibujar_feature()
        self.filtrar_canciones()

    def dibujar_feature(self):
        f = self.combo_feature.currentData()
        generos = sorted(modelo.GENEROS)
        ax = self.graf_feature.limpiar()
        cajas = ax.boxplot(
            [self.df.loc[self.df["track_genre"] == g, f] for g in generos],
            tick_labels=generos,
            patch_artist=True,
            showfliers=False,
        )
        for caja, g in zip(cajas["boxes"], generos):
            caja.set_facecolor(COLORES[g])
            caja.set_alpha(0.75)
        ax.set_ylabel(f)
        ax.spines[["top", "right"]].set_visible(False)
        self.graf_feature.draw()

    def filtrar_canciones(self):
        datos = self.df
        genero = self.combo_genero.currentData()
        texto = self.txt_buscar.text().strip().lower()
        if genero:
            datos = datos[datos["track_genre"] == genero]
        if texto:
            mascara = datos["track_name"].str.lower().str.contains(texto, regex=False) | datos[
                "artists"
            ].str.lower().str.contains(texto, regex=False)
            datos = datos[mascara]
        columnas = ["track_name", "artists", "track_genre"] + modelo.FEATURES
        mostrar = datos[columnas].head(300)
        llenar_tabla(self.tabla_canciones, mostrar)
        self.lbl_filas.setText(f"{len(datos)} canciones (se muestran hasta 300)")

    # ------------------------------------------------------------ pestaña 2
    def crear_tab_entrenamiento(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)

        tarjetas = QHBoxLayout()
        t1, self.lbl_acc_val = tarjeta(
            "Validación cruzada (5 folds)", "Promedio de los folds con los mejores hiperparámetros."
        )
        t2, self.lbl_acc_train = tarjeta(
            "Entrenamiento", "Si es mucho mayor que prueba, el árbol memoriza (overfitting)."
        )
        t3, self.lbl_acc_test = tarjeta(
            "Prueba (árbol)", "Datos que el modelo nunca vio: es la nota real."
        )
        t4, self.lbl_acc_nb = tarjeta(
            "Prueba (Naive Bayes)", "Modelo base para comparar, sin ajuste de hiperparámetros."
        )
        for t in (t1, t2, t3, t4):
            tarjetas.addWidget(t)
        layout.addLayout(tarjetas)

        fila = QHBoxLayout()
        caja_params = QGroupBox("Hiperparámetros elegidos por GridSearchCV")
        self.form_params = QFormLayout(caja_params)
        fila.addWidget(caja_params, 1)

        caja_grilla = QGroupBox("Grilla probada")
        v = QVBoxLayout(caja_grilla)
        for nombre, valores in modelo.PARAMS.items():
            v.addWidget(QLabel(f"{nombre}: {', '.join(str(x) for x in valores)}"))
        self.lbl_combinaciones = QLabel()
        self.lbl_combinaciones.setObjectName("ayuda")
        self.lbl_combinaciones.setWordWrap(True)
        v.addWidget(self.lbl_combinaciones)
        fila.addWidget(caja_grilla, 1)
        layout.addLayout(fila)

        caja_ranking = QGroupBox("Las 10 mejores combinaciones (accuracy promedio en validación)")
        v = QVBoxLayout(caja_ranking)
        self.tabla_ranking = QTableWidget()
        self.tabla_ranking.setEditTriggers(QTableWidget.NoEditTriggers)
        v.addWidget(self.tabla_ranking)
        layout.addWidget(caja_ranking, 1)
        return tab

    # ------------------------------------------------------------ pestaña 3
    def crear_tab_resultados(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)

        caja_matriz = QGroupBox("Matriz de confusión (conjunto de prueba)")
        v = QVBoxLayout(caja_matriz)
        opciones = QHBoxLayout()
        self.radio_arbol = QRadioButton("Árbol de decisión")
        self.radio_nb = QRadioButton("Naive Bayes")
        self.radio_arbol.setChecked(True)
        self.radio_arbol.toggled.connect(self.dibujar_matriz)
        opciones.addWidget(self.radio_arbol)
        opciones.addWidget(self.radio_nb)
        opciones.addStretch()
        v.addLayout(opciones)
        self.graf_matriz = Grafico(5, 4.5)
        v.addWidget(self.graf_matriz)
        ayuda = QLabel("Filas: género real. Columnas: género predicho. La diagonal son los aciertos.")
        ayuda.setObjectName("ayuda")
        v.addWidget(ayuda)
        layout.addWidget(caja_matriz, 1)

        derecha = QVBoxLayout()
        caja_reporte = QGroupBox("Métricas por género")
        v = QVBoxLayout(caja_reporte)
        self.tabla_reporte = QTableWidget()
        self.tabla_reporte.setEditTriggers(QTableWidget.NoEditTriggers)
        v.addWidget(self.tabla_reporte)
        ayuda = QLabel(
            "Precision: de las que predijo como ese género, cuántas lo eran. "
            "Recall: de las que eran de ese género, cuántas encontró."
        )
        ayuda.setObjectName("ayuda")
        ayuda.setWordWrap(True)
        v.addWidget(ayuda)
        derecha.addWidget(caja_reporte)

        caja_imp = QGroupBox("Importancia de cada feature en el árbol")
        v = QVBoxLayout(caja_imp)
        self.graf_importancia = Grafico(5, 3)
        v.addWidget(self.graf_importancia)
        derecha.addWidget(caja_imp)
        layout.addLayout(derecha, 1)
        return tab

    def dibujar_matriz(self):
        if not self.r:
            return
        usar_arbol = self.radio_arbol.isChecked()
        matriz = self.r["matriz"] if usar_arbol else self.r["matriz_nb"]
        clases = self.r["clases"]
        ax = self.graf_matriz.limpiar()
        ax.imshow(matriz, cmap="Blues")
        ax.set_xticks(range(len(clases)), clases, rotation=30, ha="right")
        ax.set_yticks(range(len(clases)), clases)
        ax.set_xlabel("Predicho")
        ax.set_ylabel("Real")
        limite = matriz.max() / 2
        for i in range(len(clases)):
            for j in range(len(clases)):
                color = "white" if matriz[i, j] > limite else "#1d2433"
                ax.text(j, i, matriz[i, j], ha="center", va="center", color=color)
        acc = self.r["acc_prueba"] if usar_arbol else self.r["acc_nb"]
        nombre = "Árbol" if usar_arbol else "Naive Bayes"
        ax.set_title(f"{nombre}: accuracy {acc:.1%}")
        self.graf_matriz.draw()

    # ------------------------------------------------------------ pestaña 4
    def crear_tab_arbol(self):
        tab = QWidget()
        layout = QVBoxLayout(tab)
        controles = QHBoxLayout()
        controles.addWidget(QLabel("Niveles a mostrar:"))
        self.spin_niveles = QSpinBox()
        self.spin_niveles.setRange(1, 4)
        self.spin_niveles.setValue(2)
        self.spin_niveles.valueChanged.connect(self.dibujar_arbol)
        controles.addWidget(self.spin_niveles)
        self.lbl_arbol = QLabel()
        self.lbl_arbol.setObjectName("ayuda")
        controles.addWidget(self.lbl_arbol, 1)
        layout.addLayout(controles)
        self.graf_arbol = Grafico(12, 6)
        layout.addWidget(self.graf_arbol, 1)
        return tab

    def dibujar_arbol(self):
        if not self.r:
            return
        arbol = self.r["arbol"]
        self.graf_arbol.figura.clear()
        ax = self.graf_arbol.figura.add_subplot(111)
        niveles = self.spin_niveles.value()
        nodos = plot_tree(
            arbol,
            feature_names=modelo.FEATURES,
            class_names=self.r["clases"],
            filled=True,
            rounded=True,
            fontsize={1: 13, 2: 12, 3: 8, 4: 6}[niveles],
            max_depth=niveles,
            impurity=False,
            proportion=True,
            ax=ax,
        )
        # Saco la línea "value = [...]" de cada nodo para que el árbol se lea mejor:
        # queda la pregunta, el % de canciones y el género mayoritario.
        for nodo in nodos:
            lineas = nodo.get_text().split("\n")
            nodo.set_text("\n".join(l for l in lineas if not l.startswith("value")))
        self.graf_arbol.draw()
        self.lbl_arbol.setText(
            f"El árbol completo tiene profundidad {arbol.get_depth()} y {arbol.get_n_leaves()} hojas. "
            "Cada nodo muestra la pregunta, el % de canciones que llega y el género mayoritario."
        )

    # ------------------------------------------------------------ pestaña 5
    def crear_tab_prediccion(self):
        tab = QWidget()
        layout = QHBoxLayout(tab)

        caja_form = QGroupBox("Características de la canción")
        v = QVBoxLayout(caja_form)
        cargar = QHBoxLayout()
        self.combo_cancion = QComboBox()
        self.combo_cancion.setMinimumWidth(260)
        btn_cargar = QPushButton("Cargar")
        btn_cargar.setObjectName("secundario")
        btn_cargar.clicked.connect(self.cargar_cancion)
        cargar.addWidget(QLabel("Canción del conjunto de prueba:"))
        cargar.addWidget(self.combo_cancion, 1)
        cargar.addWidget(btn_cargar)
        v.addLayout(cargar)

        grilla = QGridLayout()
        self.controles = {}
        for fila, f in enumerate(modelo.FEATURES):
            minimo, maximo, paso = RANGOS[f]
            etiqueta = QLabel(f)
            etiqueta.setToolTip(modelo.DESCRIPCION[f])
            slider = QSlider(Qt.Horizontal)
            slider.setRange(0, int(round((maximo - minimo) / paso)))
            spin = QDoubleSpinBox()
            spin.setRange(minimo, maximo)
            spin.setSingleStep(paso)
            spin.setDecimals(2 if paso < 1 else 1)
            # Slider y spinbox se mantienen sincronizados con señales.
            slider.valueChanged.connect(
                lambda n, s=spin, m=minimo, p=paso: s.setValue(m + n * p)
            )
            spin.valueChanged.connect(
                lambda x, sl=slider, m=minimo, p=paso: sl.setValue(int(round((x - m) / p)))
            )
            spin.valueChanged.connect(self.valor_editado)
            grilla.addWidget(etiqueta, fila, 0)
            grilla.addWidget(slider, fila, 1)
            grilla.addWidget(spin, fila, 2)
            self.controles[f] = spin
        v.addLayout(grilla)
        ayuda = QLabel(
            "Cada cambio vuelve a predecir. Pasá el mouse sobre un nombre para ver qué mide."
        )
        ayuda.setObjectName("ayuda")
        v.addWidget(ayuda)
        v.addStretch()
        layout.addWidget(caja_form, 1)

        caja_res = QGroupBox("Predicción del árbol")
        v = QVBoxLayout(caja_res)
        self.lbl_prediccion = QLabel("…")
        self.lbl_prediccion.setObjectName("prediccion")
        self.lbl_real = QLabel()
        self.lbl_real.setObjectName("ayuda")
        v.addWidget(self.lbl_prediccion)
        v.addWidget(self.lbl_real)
        self.graf_probas = Grafico(5, 3.2)
        v.addWidget(self.graf_probas, 1)
        ayuda = QLabel(
            "La probabilidad es la proporción de cada género en la hoja del árbol donde cae la canción."
        )
        ayuda.setObjectName("ayuda")
        ayuda.setWordWrap(True)
        v.addWidget(ayuda)
        layout.addWidget(caja_res, 1)
        self.genero_real = None
        self.cargando = False
        return tab

    def llenar_canciones_prueba(self):
        self.combo_cancion.clear()
        y_test = self.r["y_test"]
        for indice in self.r["x_test"].index[:200]:
            fila = self.df.loc[indice]
            texto = f"{fila['track_name']} · {fila['artists']} ({y_test.loc[indice]})"
            self.combo_cancion.addItem(texto[:80], indice)

    def cargar_cancion(self):
        indice = self.combo_cancion.currentData()
        if indice is None:
            return
        valores = self.r["x_test"].loc[indice]
        self.cargando = True  # para no predecir 9 veces seguidas
        for f, spin in self.controles.items():
            spin.setValue(float(valores[f]))
        self.cargando = False
        self.genero_real = self.r["y_test"].loc[indice]
        self.predecir()

    def valor_editado(self):
        """Slot de cada spinbox: si el usuario toca un valor, ya no es la canción real."""
        if self.cargando:
            return
        self.genero_real = None
        self.predecir()

    def predecir(self):
        if not self.r:
            return
        valores = {f: spin.value() for f, spin in self.controles.items()}
        genero, probas = modelo.predecir(self.r["arbol"], valores)
        self.lbl_prediccion.setText(genero)
        self.lbl_prediccion.setStyleSheet(f"color: {COLORES[genero]};")
        if self.genero_real is not None:
            acierto = "acertó" if genero == self.genero_real else "se equivocó"
            self.lbl_real.setText(f"Género real: {self.genero_real} · el modelo {acierto}")
        else:
            self.lbl_real.setText("Valores cargados a mano")
        clases = list(probas)
        ax = self.graf_probas.limpiar()
        ax.barh(clases, [probas[c] for c in clases], color=[COLORES[c] for c in clases])
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
        ax.invert_yaxis()
        ax.spines[["top", "right"]].set_visible(False)
        self.graf_probas.draw()

    # ------------------------------------------------------- entrenamiento
    def entrenar(self):
        self.btn_entrenar.setEnabled(False)
        for i in range(1, self.tabs.count()):
            self.tabs.setTabEnabled(i, False)
        self.lbl_estado.setText(
            "Entrenando: GridSearchCV prueba "
            f"{len(modelo.PARAMS['max_depth']) * 3 * 3 * 2} combinaciones con 5 folds…"
        )
        # Patrón de Qt: el trabajo pesado va en un QThread y avisa con una señal.
        self.hilo = QThread()
        self.entrenador = Entrenador(self.df)
        self.entrenador.moveToThread(self.hilo)
        self.hilo.started.connect(self.entrenador.ejecutar)
        self.entrenador.terminado.connect(self.mostrar_resultados)
        self.entrenador.error.connect(self.mostrar_error)
        self.entrenador.terminado.connect(self.hilo.quit)
        self.entrenador.error.connect(self.hilo.quit)
        self.hilo.start()

    def mostrar_error(self, mensaje):
        self.lbl_estado.setText("Error al entrenar: " + mensaje)
        self.btn_entrenar.setEnabled(True)

    def mostrar_resultados(self, r):
        self.r = r
        self.lbl_acc_val.setText(f"{r['acc_validacion']:.1%}")
        self.lbl_acc_train.setText(f"{r['acc_entrenamiento']:.1%}")
        self.lbl_acc_test.setText(f"{r['acc_prueba']:.1%}")
        self.lbl_acc_nb.setText(f"{r['acc_nb']:.1%}")

        while self.form_params.rowCount():
            self.form_params.removeRow(0)
        for nombre, valor in r["mejores_params"].items():
            self.form_params.addRow(nombre + ":", QLabel(str(valor)))
        self.lbl_combinaciones.setText(
            f"{r['combinaciones']} combinaciones × 5 folds = {r['combinaciones'] * 5} "
            f"árboles entrenados. Train: {r['n_train']} canciones, test: {r['n_test']}."
        )

        ranking = r["ranking"].copy()
        filas = []
        for _, fila in ranking.iterrows():
            p = fila["params"]
            filas.append(
                [
                    p["criterion"],
                    str(p["max_depth"]),
                    p["min_samples_split"],
                    p["min_samples_leaf"],
                    f"{fila['mean_test_score']:.3f}",
                    f"± {fila['std_test_score']:.3f}",
                ]
            )
        llenar_tabla_lista(
            self.tabla_ranking,
            ["criterion", "max_depth", "min_samples_split", "min_samples_leaf", "accuracy", "desvío"],
            filas,
        )

        rep = r["reporte"]
        filas = [
            [g, f"{rep[g]['precision']:.2f}", f"{rep[g]['recall']:.2f}", f"{rep[g]['f1-score']:.2f}", int(rep[g]["support"])]
            for g in r["clases"]
        ]
        llenar_tabla_lista(
            self.tabla_reporte, ["género", "precision", "recall", "f1", "canciones"], filas
        )

        imp = sorted(r["importancias"].items(), key=lambda kv: kv[1])
        ax = self.graf_importancia.limpiar()
        ax.barh([k for k, _ in imp], [v for _, v in imp], color="#2f5bd3")
        ax.spines[["top", "right"]].set_visible(False)
        self.graf_importancia.draw()

        self.dibujar_matriz()
        self.dibujar_arbol()
        self.llenar_canciones_prueba()
        self.cargar_cancion()

        for i in range(1, self.tabs.count()):
            self.tabs.setTabEnabled(i, True)
        self.btn_entrenar.setEnabled(True)
        self.lbl_estado.setText(
            f"Modelo listo. Mejor árbol: {r['mejores_params']} · accuracy de prueba {r['acc_prueba']:.1%}"
        )


def llenar_tabla(tabla, df):
    """Carga un DataFrame en un QTableWidget."""
    filas = [[v if not isinstance(v, float) else round(v, 3) for v in fila] for fila in df.values]
    llenar_tabla_lista(tabla, list(df.columns), filas)


def llenar_tabla_lista(tabla, columnas, filas):
    tabla.setColumnCount(len(columnas))
    tabla.setHorizontalHeaderLabels(columnas)
    tabla.setRowCount(len(filas))
    for i, fila in enumerate(filas):
        for j, valor in enumerate(fila):
            tabla.setItem(i, j, QTableWidgetItem(str(valor)))
    tabla.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeToContents)
    tabla.verticalHeader().setVisible(False)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(ESTILO)
    ventana = VentanaPrincipal()
    ventana.show()
    sys.exit(app.exec())
