from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


ATRIBUTOS = {
    "danceability": "Facilidad para bailar (0–1)",
    "energy": "Energía (0–1)",
    "loudness": "Sonoridad (dB)",
    "speechiness": "Presencia de voz hablada (0–1)",
    "acousticness": "Carácter acústico (0–1)",
    "instrumentalness": "Carácter instrumental (0–1)",
    "liveness": "Presencia de público (0–1)",
    "valence": "Positividad musical (0–1)",
    "tempo": "Tempo (BPM)",
}


@dataclass
class Resultado:
    modelo: Pipeline
    prueba: pd.DataFrame
    n_train: int
    parametros: dict
    acierto_train: float
    acierto: float
    matriz: object
    descripcion: str = "K vecinos más cercanos (KNN) · atributos estandarizados"


def preparar_datos():
    columnas = list(ATRIBUTOS)
    datos = pd.read_csv(Path(__file__).with_name("dataset.csv"),
                        usecols=columnas + ["artists", "track_name", "track_genre", "track_id"])
    datos = datos.dropna(subset=columnas + ["track_id", "track_genre"])
    # Una sola etiqueta objetivo por canción. Cada ID participa una única vez.
    etiquetas_por_id = datos.groupby("track_id").track_genre.transform("nunique")
    datos = datos[etiquetas_por_id == 1].drop_duplicates("track_id")
    return train_test_split(datos, test_size=0.2, random_state=214159, stratify=datos.track_genre)


def crear_modelo():
    return Pipeline([("escala", StandardScaler()),
                     ("knn", KNeighborsClassifier(n_neighbors=15, weights="distance"))])


def ajustar():
    entrenamiento, _ = preparar_datos()
    busqueda = GridSearchCV(crear_modelo(),
                            {"knn__n_neighbors": [3, 7, 15], "knn__weights": ["uniform", "distance"]},
                            cv=5, scoring="accuracy")
    busqueda.fit(entrenamiento[list(ATRIBUTOS)], entrenamiento.track_genre)
    print("Mejores parámetros:", busqueda.best_params_)
    print(f"Exactitud de validación: {busqueda.best_score_:.2%}")


def entrenar():
    columnas = list(ATRIBUTOS)
    entrenamiento, prueba = preparar_datos()
    x = entrenamiento[columnas]
    y = entrenamiento.track_genre
    modelo = crear_modelo().fit(x, y)
    predicciones = modelo.predict(prueba[columnas])
    return Resultado(modelo=modelo, prueba=prueba, n_train=len(y),
                     parametros={k: modelo.get_params()[k] for k in ('knn__n_neighbors', 'knn__weights')},
                     acierto_train=modelo.score(x, y),
                     acierto=(prueba.track_genre == predicciones).mean(),
                     matriz=confusion_matrix(prueba.track_genre, predicciones, labels=modelo.classes_))


def predecir(modelo, valores):
    entrada = pd.DataFrame([valores], columns=list(ATRIBUTOS))
    return modelo.predict(entrada)[0]


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--ajustar", action="store_true", help="Repetir la búsqueda en entrenamiento")
    if parser.parse_args().ajustar:
        ajustar()
        raise SystemExit
    resultado = entrenar()
    print(resultado.descripcion)
    print("Parámetros:", resultado.parametros)
    print(f"Prueba: {resultado.acierto:.2%}")
    print(pd.DataFrame(resultado.matriz, index=resultado.modelo.classes_, columns=resultado.modelo.classes_))

