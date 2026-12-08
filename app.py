import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication, QComboBox, QDoubleSpinBox, QFormLayout, QHBoxLayout,
    QLabel, QMainWindow, QMessageBox, QPushButton, QTabWidget,
    QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget, QHeaderView,
    QAbstractItemView,
)

from musicalgenre import ATRIBUTOS, entrenar, predecir


class Ventana(QMainWindow):
    def __init__(self, resultado):
        super().__init__()
        self.r = resultado
        self.setWindowTitle("Géneros musicales · Programación III")
        self.resize(860, 650)
        tabs = QTabWidget()
        self.setCentralWidget(tabs)
        tabs.addTab(self.pagina_prediccion(), "Clasificar canción")
        tabs.addTab(self.pagina_evaluacion(), "Evaluación del modelo")

    def pagina_prediccion(self):
        pagina = QWidget()
        layout = QVBoxLayout(pagina)
        layout.addWidget(QLabel("<h2>Clasificar una canción</h2>"))
        layout.addWidget(QLabel("Elegí una canción de prueba o modificá sus características para explorar otro perfil."))
        self.genero = QComboBox()
        self.genero.addItem("Todos los géneros")
        self.genero.addItems(list(self.r.modelo.classes_))
        layout.addWidget(QLabel("Filtrar canciones de prueba por género real"))
        layout.addWidget(self.genero)
        self.selector = QComboBox()
        self.selector.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        layout.addWidget(self.selector)
        formulario = QFormLayout()
        self.campos = {}
        for clave, nombre in ATRIBUTOS.items():
            campo = QDoubleSpinBox()
            campo.setDecimals(8)
            minimo, maximo = {"tempo": (0, 500), "loudness": (-100, 10)}.get(clave, (0, 1))
            campo.setRange(minimo, maximo)
            campo.setSingleStep(1 if clave in ("tempo", "loudness") else 0.05)
            campo.valueChanged.connect(self.editar)
            formulario.addRow(nombre, campo)
            self.campos[clave] = campo
        layout.addLayout(formulario)
        botones = QHBoxLayout()
        calcular = QPushButton("Predecir género")
        calcular.clicked.connect(self.clasificar)
        restaurar = QPushButton("Restaurar canción")
        restaurar.clicked.connect(lambda: self.cargar_cancion(self.selector.currentIndex()))
        botones.addWidget(calcular)
        botones.addWidget(restaurar)
        layout.addLayout(botones)
        self.etiqueta = QLabel()
        self.salida = QLabel()
        self.salida.setObjectName("resultado")
        layout.addWidget(self.etiqueta)
        layout.addWidget(self.salida)
        layout.addStretch()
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
        fila = self.visibles.iloc[indice]
        for clave, campo in self.campos.items():
            campo.blockSignals(True)
            campo.setValue(float(fila[clave]))
            campo.blockSignals(False)
        self.etiqueta.setText(f"Género del dataset · {fila.track_genre}")
        self.clasificar()

    def editar(self):
        self.etiqueta.setText("Perfil editado · género real desconocido")
        self.salida.setText("Presioná «Predecir género» para actualizar.")

    def clasificar(self):
        valores = {clave: campo.value() for clave, campo in self.campos.items()}
        self.salida.setText(f"Género predicho · {predecir(self.r.modelo, valores)}")

    def pagina_evaluacion(self):
        pagina = QWidget()
        layout = QVBoxLayout(pagina)
        layout.addWidget(QLabel("<h2>Resultados del clasificador</h2>"))
        layout.addWidget(QLabel(self.r.descripcion))
        layout.addWidget(QLabel(f"Entrenamiento: {self.r.n_train} canciones   ·   Prueba: {len(self.r.prueba)} canciones"))
        layout.addWidget(QLabel(f"Exactitud en entrenamiento: {self.r.acierto_train:.1%}   ·   "
                                f"Prueba: {self.r.acierto:.1%}   ·   Géneros: {len(self.r.modelo.classes_)}"))
        parametros = QLabel("Hiperparámetros elegidos · " + ", ".join(
            f"{k.split('__')[-1]} = {v}" for k, v in self.r.parametros.items()))
        parametros.setWordWrap(True)
        layout.addWidget(parametros)
        layout.addWidget(QLabel("<h3>Matriz de confusión</h3>Filas: género real. Columnas: género predicho. Celdas vacías: cero."))
        clases = list(self.r.modelo.classes_)
        tabla = QTableWidget(len(clases), len(clases))
        tabla.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        tabla.setHorizontalHeaderLabels(clases)
        tabla.setVerticalHeaderLabels(clases)
        tabla.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Interactive)
        for i, fila in enumerate(self.r.matriz):
            for j, valor in enumerate(fila):
                if valor == 0:
                    continue
                item = QTableWidgetItem(str(valor))
                item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                tabla.setItem(i, j, item)
        layout.addWidget(tabla)
        return pagina


if __name__ == "__main__":
    app = QApplication(sys.argv)
    app.setStyleSheet("""
        QWidget { font-family: 'Segoe UI'; font-size: 14px; }
        QPushButton { background: #204c55; color: white; padding: 8px; border-radius: 4px; }
        QPushButton:hover { background: #30646e; }
        QDoubleSpinBox, QComboBox { padding: 3px; }
        QLabel#resultado { background: #d6ece6; color: #123c34; font-size: 19px; padding: 12px; }
    """)
    try:
        resultado = entrenar()
    except (OSError, ValueError, KeyError) as error:
        QMessageBox.critical(None, "Error al preparar el modelo", str(error))
        sys.exit(1)
    ventana = Ventana(resultado)
    ventana.show()
    sys.exit(app.exec())
