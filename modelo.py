"""Lógica del TP (misma que musicalgenre.py) separada de la interfaz.

La interfaz (interfaz.py) solo llama a cargar_datos() y entrenar() y muestra
lo que devuelven. Así la parte de Data Science no depende de PySide6 y se
puede probar o reutilizar sola.
"""
from pathlib import Path

import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier

RUTA_DATASET = Path(__file__).with_name("dataset.csv")

GENEROS = ["tango", "reggaeton", "heavy-metal", "classical", "techno"]

FEATURES = [
    "danceability",
    "energy",
    "loudness",
    "speechiness",
    "acousticness",
    "instrumentalness",
    "liveness",
    "valence",
    "tempo",
]

# Texto en castellano para mostrar cada feature en la interfaz.
DESCRIPCION = {
    "danceability": "Qué tan bailable es (0 a 1)",
    "energy": "Intensidad y actividad (0 a 1)",
    "loudness": "Volumen promedio en dB (negativo)",
    "speechiness": "Presencia de voz hablada (0 a 1)",
    "acousticness": "Qué tan acústica es (0 a 1)",
    "instrumentalness": "Probabilidad de no tener voz (0 a 1)",
    "liveness": "Probabilidad de ser en vivo (0 a 1)",
    "valence": "Positividad o alegría (0 a 1)",
    "tempo": "Pulsos por minuto (BPM)",
}

PARAMS = {
    "max_depth": [2, 3, 4, 5, 8, None],
    "min_samples_split": [2, 10, 20],
    "min_samples_leaf": [1, 5, 10],
    "criterion": ["gini", "entropy"],
}


def cargar_datos(ruta=RUTA_DATASET):
    """Lee el CSV y aplica la misma limpieza que el TP."""
    df = pd.read_csv(ruta)
    df = df[df["track_genre"].isin(GENEROS)]
    df = df.drop_duplicates(subset="track_id", keep=False)
    df = df.dropna(subset=FEATURES + ["track_id", "track_genre"])
    return df


def entrenar(df, params=None, cv=5):
    """Entrena el árbol con GridSearchCV y el Naive Bayes de comparación.

    Devuelve un diccionario con todo lo que la interfaz necesita mostrar.
    """
    x = df[FEATURES]
    y = df["track_genre"]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=214159, stratify=y
    )

    search = GridSearchCV(
        estimator=DecisionTreeClassifier(random_state=1414213),
        param_grid=params or PARAMS,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,
    )
    search.fit(x_train, y_train)

    arbol = search.best_estimator_
    y_pred = arbol.predict(x_test)

    nb = GaussianNB()
    nb.fit(x_train, y_train)
    y_pred_nb = nb.predict(x_test)

    # Tabla con las 10 mejores combinaciones probadas por GridSearchCV.
    ranking = pd.DataFrame(search.cv_results_)
    ranking = ranking.sort_values("rank_test_score").head(10)

    return {
        "arbol": arbol,
        "nb": nb,
        "clases": list(arbol.classes_),
        "mejores_params": search.best_params_,
        "acc_validacion": search.best_score_,
        "acc_entrenamiento": arbol.score(x_train, y_train),
        "acc_prueba": accuracy_score(y_test, y_pred),
        "acc_nb": accuracy_score(y_test, y_pred_nb),
        "matriz": confusion_matrix(y_test, y_pred, labels=arbol.classes_),
        "matriz_nb": confusion_matrix(y_test, y_pred_nb, labels=arbol.classes_),
        "reporte": classification_report(
            y_test, y_pred, output_dict=True, zero_division=0
        ),
        "importancias": dict(zip(FEATURES, arbol.feature_importances_)),
        "ranking": ranking[["params", "mean_test_score", "std_test_score"]],
        "combinaciones": len(search.cv_results_["params"]),
        "x_test": x_test,
        "y_test": y_test,
        "y_pred": y_pred,
        "n_train": len(x_train),
        "n_test": len(x_test),
    }


def predecir(arbol, valores):
    """Predice el género de una canción a partir de un dict feature -> valor.

    Devuelve el género y las probabilidades de cada clase (proporción de
    canciones de cada género en la hoja donde cae la canción).
    """
    fila = pd.DataFrame([valores], columns=FEATURES)
    genero = arbol.predict(fila)[0]
    probas = dict(zip(arbol.classes_, arbol.predict_proba(fila)[0]))
    return genero, probas


if __name__ == "__main__":
    datos = cargar_datos()
    r = entrenar(datos)
    print("Mejores parámetros:", r["mejores_params"])
    print("Accuracy de prueba (árbol):", round(r["acc_prueba"], 4))
    print("Accuracy de prueba (Naive Bayes):", round(r["acc_nb"], 4))
