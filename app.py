import sys

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QMainWindow, QMessageBox, QProgressBar, QPushButton, QSplashScreen,
    QTabWidget, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget, QHeaderView,
    QAbstractItemView,
)

from musicalgenre import ATRIBUTOS, entrenar, predecir

# Paleta de la interfaz. Se usa en el QSS y en la matriz de confusión.
FONDO = "#12101c"
SUPERFICIE = "#1c1929"
BORDE = "#2e2a40"
TEXTO = "#ece9f5"
TEXTO_SUAVE = "#a19cb8"
ACENTO = "#ff6b4a"
ACIERTO = "#3ccf91"
ERROR = "#ff5d73"

# Rango de cada atributo para dibujar su barra de nivel.
RANGOS = {"tempo": (0, 250), "loudness": (-60, 5)}

ESTILO = f"""
QMainWindow, QWidget#pagina {{ background: {FONDO}; }}
QWidget {{ color: {TEXTO}; font-family: 'Segoe UI'; font-size: 14px; }}
QLabel {{ background: transparent; }}

QLabel#titulo {{ font-size: 26px; font-weight: 700; }}
QLabel#subtitulo, QLabel#ayuda {{ color: {TEXTO_SUAVE}; }}
QLabel#seccion {{ font-size: 12px; font-weight: 700; letter-spacing: 1px; color: {TEXTO_SUAVE}; }}

QTabWidget::pane {{ border: none; border-top: 1px solid {BORDE}; top: -1px; }}
QTabBar {{ background: transparent; }}
QTabBar::tab {{ background: transparent; color: {TEXTO_SUAVE}; padding: 10px 18px;
               margin-right: 6px; border-bottom: 3px solid transparent; font-weight: 600; }}
QTabBar::tab:selected {{ color: {TEXTO}; border-bottom: 3px solid {ACENTO}; }}
QTabBar::tab:hover {{ color: {TEXTO}; }}

QFrame#tarjeta {{ background: {SUPERFICIE}; border: 1px solid {BORDE}; border-radius: 14px; }}
QLabel#valor {{ font-size: 30px; font-weight: 700; color: {ACENTO}; }}
QLabel#chip {{ background: #2a2540; color: {TEXTO}; border-radius: 10px; padding: 4px 10px; }}

QLabel#prediccion {{ font-size: 34px; font-weight: 700; color: {ACENTO}; }}
QLabel#real {{ font-size: 15px; }}
QLabel#veredicto {{ border-radius: 10px; padding: 6px 12px; font-weight: 700; }}
QLabel#veredicto[estado="acierto"] {{ background: #173a2c; color: {ACIERTO}; }}
QLabel#veredicto[estado="error"] {{ background: #42182a; color: {ERROR}; }}
QLabel#veredicto[estado="editado"] {{ background: #2a2540; color: {TEXTO_SUAVE}; }}

QComboBox, QDoubleSpinBox {{ background: #25213a; border: 1px solid {BORDE}; border-radius: 8px;
                            padding: 7px 10px; min-height: 22px; }}
QComboBox:hover, QDoubleSpinBox:hover {{ border-color: {ACENTO}; }}
QComboBox:focus, QDoubleSpinBox:focus {{ border: 2px solid {ACENTO}; }}
QComboBox QAbstractItemView {{ background: {SUPERFICIE}; border: 1px solid {BORDE};
                              selection-background-color: {ACENTO}; selection-color: {FONDO}; }}

QPushButton {{ background: {ACENTO}; color: {FONDO}; border: none; border-radius: 10px;
              padding: 10px 20px; font-weight: 700; min-height: 24px; }}
QPushButton:hover {{ background: #ff8566; }}
QPushButton:pressed {{ background: #e5553a; }}
QPushButton:focus {{ outline: none; border: 2px solid {TEXTO}; }}
QPushButton#secundario {{ background: transparent; color: {TEXTO}; border: 1px solid {BORDE}; }}
QPushButton#secundario:hover {{ border-color: {ACENTO}; color: {ACENTO}; }}

QProgressBar {{ background: #25213a; border: none; border-radius: 4px; max-height: 8px; }}
QProgressBar::chunk {{ border-radius: 4px; background: qlineargradient(x1:0, y1:0, x2:1, y2:0,
                       stop:0 #8b5cf6, stop:1 {ACENTO}); }}

QTableWidget {{ background: {SUPERFICIE}; gridline-color: {BORDE}; border: 1px solid {BORDE};
               border-radius: 10px; font-size: 12px; }}
QTableWidget::item:selected {{ background: {ACENTO}; color: {FONDO}; }}
QHeaderView::section {{ background: #25213a; color: {TEXTO_SUAVE}; border: none;
                       border-right: 1px solid {BORDE}; border-bottom: 1px solid {BORDE};
                       padding: 4px 6px; font-size: 12px; }}
QTableCornerButton::section {{ background: #25213a; border: none; }}
QScrollBar:vertical, QScrollBar:horizontal {{ background: {FONDO}; border: none; width: 10px; height: 10px; }}
QScrollBar::handle {{ background: #3a3552; border-radius: 5px; min-height: 30px; min-width: 30px; }}
QScrollBar::add-line, QScrollBar::sub-line {{ width: 0; height: 0; }}
QToolTip {{ background: {SUPERFICIE}; color: {TEXTO}; border: 1px solid {BORDE}; padding: 6px; }}
"""


def etiqueta(texto, nombre=None, ajustar=False):
    """Crea un QLabel con un objectName para que el QSS le aplique su estilo."""
    label = QLabel(texto)
    if nombre:
        label.setObjectName(nombre)
    label.setWordWrap(ajustar)
    return label


def tarjeta():
    """Recuadro redondeado que agrupa contenido (se estiliza con QFrame#tarjeta)."""
    marco = QFrame()
    marco.setObjectName("tarjeta")
    layout = QVBoxLayout(marco)
    layout.setContentsMargins(20, 18, 20, 18)
    layout.setSpacing(10)
    return marco, layout


class Ventana(QMainWindow):
    def __init__(self, resultado):
        super().__init__()
        self.r = resultado
        self.fila = None  # canción cargada, para predecir con sus valores exactos
        self.editado = False
        self.setWindowTitle("Géneros musicales · Programación III")
        self.resize(1100, 760)

        central = QWidget()
        central.setObjectName("pagina")
        principal = QVBoxLayout(central)
        principal.setContentsMargins(28, 22, 28, 22)
        principal.setSpacing(14)

        encabezado = QHBoxLayout()
        textos = QVBoxLayout()
        textos.setSpacing(2)
        textos.addWidget(etiqueta("Clasificador de géneros musicales", "titulo"))
        textos.addWidget(etiqueta(
            f"{self.r.descripcion}  ·  {len(self.r.modelo.classes_)} géneros  ·  "
            f"{self.r.n_train + len(self.r.prueba):,} canciones".replace(",", "."), "subtitulo"))
        encabezado.addLayout(textos, 1)
        encabezado.addWidget(etiqueta(f"Exactitud en prueba  {self.r.acierto:.1%}", "chip"),
                             alignment=Qt.AlignmentFlag.AlignVCenter)
        principal.addLayout(encabezado)

        tabs = QTabWidget()
        tabs.addTab(self.pagina_prediccion(), "Clasificar canción")
        tabs.addTab(self.pagina_evaluacion(), "Evaluación del modelo")
        principal.addWidget(tabs, 1)
        self.setCentralWidget(central)

    # ------------------------------------------------------------ predicción
    def pagina_prediccion(self):
        pagina = QWidget()
        pagina.setObjectName("pagina")
        columnas = QHBoxLayout(pagina)
        columnas.setContentsMargins(0, 14, 0, 0)
        columnas.setSpacing(16)

        # Columna izquierda: elegir canción y editar sus atributos.
        caja, layout = tarjeta()
        layout.addWidget(etiqueta("ELEGÍ UNA CANCIÓN DE PRUEBA", "seccion"))
        filtros = QHBoxLayout()
        self.genero = QComboBox()
        self.genero.addItem("Todos los géneros")
        self.genero.addItems(list(self.r.modelo.classes_))
        self.genero.setToolTip("Filtrar canciones de prueba por género real")
        self.selector = QComboBox()
        self.selector.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        filtros.addWidget(self.genero, 1)
        filtros.addWidget(self.selector, 2)
        layout.addLayout(filtros)

        layout.addSpacing(6)
        layout.addWidget(etiqueta("CARACTERÍSTICAS DE AUDIO", "seccion"))
        grilla = QGridLayout()
        grilla.setHorizontalSpacing(14)
        grilla.setVerticalSpacing(8)
        self.campos = {}
        self.barras = {}
        for fila, (clave, nombre) in enumerate(ATRIBUTOS.items()):
            texto = etiqueta(nombre)
            texto.setToolTip(clave)
            campo = QDoubleSpinBox()
            campo.setDecimals(4)
            minimo, maximo = {"tempo": (0, 500), "loudness": (-100, 10)}.get(clave, (0, 1))
            campo.setRange(minimo, maximo)
            campo.setSingleStep(1 if clave in ("tempo", "loudness") else 0.05)
            campo.setMinimumWidth(110)
            campo.valueChanged.connect(self.editar)
            barra = QProgressBar()
            barra.setRange(0, 1000)
            barra.setTextVisible(False)
            grilla.addWidget(texto, fila, 0)
            grilla.addWidget(barra, fila, 1)
            grilla.addWidget(campo, fila, 2)
            grilla.setColumnStretch(1, 1)
            self.campos[clave] = campo
            self.barras[clave] = barra
        layout.addLayout(grilla)

        botones = QHBoxLayout()
        calcular = QPushButton("Predecir género")
        calcular.setCursor(Qt.CursorShape.PointingHandCursor)
        calcular.clicked.connect(self.clasificar)
        restaurar = QPushButton("Restaurar canción")
        restaurar.setObjectName("secundario")
        restaurar.setCursor(Qt.CursorShape.PointingHandCursor)
        restaurar.clicked.connect(lambda: self.cargar_cancion(self.selector.currentIndex()))
        botones.addWidget(calcular)
        botones.addWidget(restaurar)
        botones.addStretch()
        layout.addSpacing(6)
        layout.addLayout(botones)
        layout.addStretch()
        columnas.addWidget(caja, 3)

        # Columna derecha: resultado de la predicción.
        caja, layout = tarjeta()
        layout.addWidget(etiqueta("GÉNERO PREDICHO", "seccion"))
        self.salida = etiqueta("", "prediccion", ajustar=True)
        layout.addWidget(self.salida)
        self.veredicto = etiqueta("", "veredicto")
        layout.addWidget(self.veredicto, alignment=Qt.AlignmentFlag.AlignLeft)
        layout.addSpacing(10)
        layout.addWidget(etiqueta("GÉNERO EN EL DATASET", "seccion"))
        self.etiqueta = etiqueta("", "real", ajustar=True)
        layout.addWidget(self.etiqueta)
        layout.addSpacing(10)
        self.cancion = etiqueta("", "ayuda", ajustar=True)
        layout.addWidget(self.cancion)
        layout.addStretch()
        layout.addWidget(etiqueta(
            f"KNN busca las {self.r.parametros['knn__n_neighbors']} canciones con el perfil de audio "
            "más parecido y elige el género por votación, dando más peso a las más cercanas.",
            "ayuda", ajustar=True))
        columnas.addWidget(caja, 2)

        self.selector.currentIndexChanged.connect(self.cargar_cancion)
        self.genero.currentIndexChanged.connect(self.filtrar)
        self.filtrar()
        return pagina

    def filtrar(self):
        self.visibles = self.r.prueba
        if self.genero.currentIndex() > 0:
            self.visibles = self.visibles[self.visibles.track_genre == self.genero.currentText()]
        self.selector.blockSignals(True)
        self.selector.clear()
        self.selector.addItems((self.visibles.track_name.fillna("Sin título") + " — " +
                                self.visibles.artists.fillna("Sin artista")).tolist())
        self.selector.blockSignals(False)
        self.cargar_cancion(0)

    def cargar_cancion(self, indice):
        self.fila = self.visibles.iloc[indice]
        for clave, campo in self.campos.items():
            campo.blockSignals(True)
            campo.setValue(float(self.fila[clave]))
            campo.blockSignals(False)
            self.actualizar_barra(clave)
        self.editado = False
        self.etiqueta.setText(self.fila.track_genre)
        self.cancion.setText(f"{self.fila.track_name} — {self.fila.artists}")
        self.clasificar()

    def actualizar_barra(self, clave):
        minimo, maximo = RANGOS.get(clave, (0, 1))
        valor = (self.campos[clave].value() - minimo) / (maximo - minimo)
        self.barras[clave].setValue(int(max(0, min(1, valor)) * 1000))

    def editar(self):
        for clave in self.campos:
            self.actualizar_barra(clave)
        self.editado = True
        self.etiqueta.setText("Desconocido: el perfil fue editado")
        self.mostrar_veredicto("editado", "Presioná «Predecir género» para actualizar")

    def mostrar_veredicto(self, estado, texto):
        self.veredicto.setText(texto)
        # Propiedad dinámica: el QSS elige el color según el estado.
        self.veredicto.setProperty("estado", estado)
        self.veredicto.style().unpolish(self.veredicto)
        self.veredicto.style().polish(self.veredicto)

    def clasificar(self):
        if self.editado or self.fila is None:
            valores = {clave: campo.value() for clave, campo in self.campos.items()}
        else:
            # Sin edición se usan los valores exactos del dataset (el spinbox redondea).
            valores = {clave: float(self.fila[clave]) for clave in self.campos}
        genero = predecir(self.r.modelo, valores)
        self.salida.setText(genero)
        if self.editado:
            self.mostrar_veredicto("editado", "Perfil editado: no hay género real para comparar")
        elif genero == self.fila.track_genre:
            self.mostrar_veredicto("acierto", "✓  Coincide con el dataset")
        else:
            self.mostrar_veredicto("error", "✕  No coincide con el dataset")

    # ------------------------------------------------------------ evaluación
    def pagina_evaluacion(self):
        pagina = QWidget()
        pagina.setObjectName("pagina")
        layout = QVBoxLayout(pagina)
        layout.setContentsMargins(0, 14, 0, 0)
        layout.setSpacing(14)

        metricas = QHBoxLayout()
        metricas.setSpacing(14)
        datos = [
            ("EXACTITUD EN PRUEBA", f"{self.r.acierto:.1%}", "Canciones que el modelo nunca vio"),
            ("EXACTITUD EN ENTRENAMIENTO", f"{self.r.acierto_train:.1%}",
             "Alta porque cada canción se encuentra a sí misma"),
            ("CANCIONES", f"{self.r.n_train:,} / {len(self.r.prueba):,}".replace(",", "."),
             "Entrenamiento / prueba"),
            ("GÉNEROS", str(len(self.r.modelo.classes_)), "Al azar se acertaría menos del 1 %"),
        ]
        for titulo, valor, ayuda in datos:
            caja, v = tarjeta()
            v.addWidget(etiqueta(titulo, "seccion"))
            v.addWidget(etiqueta(valor, "valor"))
            v.addWidget(etiqueta(ayuda, "ayuda", ajustar=True))
            metricas.addWidget(caja, 1)
        layout.addLayout(metricas)

        fila = QHBoxLayout()
        fila.addWidget(etiqueta("HIPERPARÁMETROS ELEGIDOS", "seccion"))
        for k, v in self.r.parametros.items():
            fila.addWidget(etiqueta(f"{k.split('__')[-1]} = {v}", "chip"))
        fila.addStretch()
        layout.addLayout(fila)

        caja, v = tarjeta()
        v.addWidget(etiqueta("MATRIZ DE CONFUSIÓN", "seccion"))
        v.addWidget(etiqueta("Filas: género real. Columnas: género predicho. La diagonal (aciertos) "
                             "va en verde; el resto se colorea más intenso cuantos más errores hay. "
                             "Celdas vacías: cero.", "ayuda", ajustar=True))
        clases = list(self.r.modelo.classes_)
        tabla = QTableWidget(len(clases), len(clases))
        tabla.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tabla.setHorizontalHeaderLabels(clases)
        tabla.setVerticalHeaderLabels(clases)
        tabla.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        tabla.horizontalHeader().setDefaultSectionSize(86)
        tabla.verticalHeader().setDefaultSectionSize(26)
        maximo_error = max((valor for i, f in enumerate(self.r.matriz)
                            for j, valor in enumerate(f) if i != j), default=1) or 1
        maximo_acierto = max(self.r.matriz[i][i] for i in range(len(clases))) or 1
        for i, fila in enumerate(self.r.matriz):
            for j, valor in enumerate(fila):
                if valor == 0:
                    continue
                item = QTableWidgetItem(str(valor))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                item.setToolTip(f"Real: {clases[i]}\nPredicho: {clases[j]}\nCanciones: {valor}")
                # Mapa de calor: la intensidad del color depende de la cantidad.
                if i == j:
                    color = QColor(ACIERTO)
                    color.setAlphaF(0.25 + 0.75 * valor / maximo_acierto)
                else:
                    color = QColor(ACENTO)
                    color.setAlphaF(0.12 + 0.88 * valor / maximo_error)
                item.setBackground(color)
                tabla.setItem(i, j, item)
        v.addWidget(tabla)
        layout.addWidget(caja, 1)
        return pagina


def pantalla_de_carga(app):
    """Muestra un aviso mientras se entrena el modelo, que tarda unos segundos."""
    imagen = QPixmap(460, 150)
    imagen.fill(QColor(SUPERFICIE))
    splash = QSplashScreen(imagen)
    splash.showMessage("Clasificador de géneros musicales\n\nEntrenando el modelo KNN…",
                       Qt.AlignmentFlag.AlignCenter, QColor(TEXTO))
    splash.show()
    app.processEvents()
    return splash


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet(ESTILO)
    splash = pantalla_de_carga(app)
    try:
        resultado = entrenar()
    except (OSError, ValueError, KeyError) as error:
        splash.close()
        QMessageBox.critical(None, "Error al preparar el modelo", str(error))
        sys.exit(1)
    ventana = Ventana(resultado)
    ventana.show()
    splash.finish(ventana)
    sys.exit(app.exec())
