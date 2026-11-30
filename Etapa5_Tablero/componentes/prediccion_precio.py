
from pathlib import Path

import joblib
import pandas as pd


# Ruta del modelo
RUTA_MODELO = (
    Path(__file__).resolve().parent.parent
    / "modelos"
    / "modelo_regresion.joblib")


def cargar_modelo():
    """Carga el modelo de regresión entrenado."""
    return joblib.load(RUTA_MODELO)


def predecir_precio(modelo, datos_alojamiento):
    """Predice el precio por noche de un alojamiento."""

    entrada = pd.DataFrame([datos_alojamiento])

    # Verificar variables requeridas por el modelo
    columnas = list(modelo.feature_names_in_)
    faltantes = [
        columna for columna in columnas
        if columna not in entrada.columns
    ]

    if faltantes:
        raise ValueError(
            f"Faltan variables: {faltantes}"
        )

    entrada = entrada[columnas]

    prediccion = modelo.predict(entrada)

    return round(float(prediccion[0]), 2)
