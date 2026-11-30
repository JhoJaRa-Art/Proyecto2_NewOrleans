
from pathlib import Path
from functools import lru_cache
import json
import re

import joblib
import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]

MODELOS = (
    RAIZ
    / "Etapa4_ModelosPredictivos"
    / "Soportes 4b"
    / "artefactos_modelo"
)

LAT0 = 29.9574
LON0 = -90.0620

# 2. CARGAR MODELO, PREPROCESADOR Y CONFIGURACIÓN

@lru_cache(maxsize=1)
def cargar_clasificador():

    from tensorflow import keras

    with open(MODELOS / "config_modelo.json",
              encoding="utf-8") as archivo:
        config = json.load(archivo)

    preprocesador = joblib.load(
        MODELOS / "preprocesador.joblib"
    )

    modelo = keras.models.load_model(
        MODELOS / "modelo_clasificacion.keras",
        compile=False
    )

    return modelo, preprocesador, config


# ============================================================
# 3. FUNCIONES AUXILIARES
# ============================================================

def mediana(serie):
    valor = pd.to_numeric(
        serie, errors="coerce"
    ).median()

    if pd.isna(valor):
        raise ValueError(
            f"No hay referencia para {serie.name}"
        )

    return float(valor)


def moda(serie):
    valores = serie.dropna().mode()

    if valores.empty:
        raise ValueError(
            f"No hay categoría para {serie.name}"
        )

    return valores.iloc[0]


def leer_amenidades(valor):
    if isinstance(valor, list):
        return [str(x).strip().lower() for x in valor]

    try:
        return [
            str(x).strip().lower()
            for x in json.loads(valor)
        ]
    except (TypeError, ValueError):
        return []


def nombre_amenidad(texto):
    nombre = re.sub(
        r"[^a-z0-9]+", "_", texto
    ).strip("_")

    return "amen_" + nombre[:35]


def distancia_barrio_frances(lat, lon):
    radio = 6371.0

    p1 = np.radians(lat)
    p2 = np.radians(LAT0)

    dp = p2 - p1
    dl = np.radians(LON0 - lon)

    a = (
        np.sin(dp / 2) ** 2
        + np.cos(p1) * np.cos(p2)
        * np.sin(dl / 2) ** 2
    )

    return 2 * radio * np.arcsin(np.sqrt(a))


# ============================================================
# 4. REPRODUCIR VARIABLES DEL MODELO 4B
# ============================================================

def construir_features_4b(datos, config):

    df = datos.copy()

    # Aplicar los topes del entrenamiento
    for columna, limite in config["topes_outliers"].items():
        df[columna] = pd.to_numeric(
            df[columna], errors="coerce"
        ).clip(upper=limite)

    df["price"] = pd.to_numeric(
        df["price"], errors="coerce"
    ).clip(upper=config["tope_precio"])

    columnas_base = (
        config["num_base"] + config["cat_cols"]
    )

    X = df[columnas_base].copy()

    if config["usar_fe"]:

        amenidades = datos["amenities"].apply(
            leer_amenidades
        )

        X["n_amenities"] = amenidades.apply(len)

        for amenidad in config["top_amenidades"]:
            columna = nombre_amenidad(amenidad)

            X[columna] = amenidades.apply(
                lambda lista: int(amenidad in lista)
            )

        X["dist_barrio_frances_km"] = (
            distancia_barrio_frances(
                df["latitude"],
                df["longitude"]
            )
        )

        capacidad = df["accommodates"].clip(lower=1)

        X["price_per_person"] = df["price"] / capacidad
        X["log_price"] = np.log1p(df["price"])

        X["log_host_listings"] = np.log1p(
            df["host_listings_count"]
        )

        X["beds_per_person"] = df["beds"] / capacidad

        X["bath_per_bedroom"] = (
            df["bathrooms"]
            / df["bedrooms"].clip(lower=1)
        )

        X["host_tenure_years"] = (
            df["hosts_time_as_host_years"]
            + df["hosts_time_as_host_months"] / 12
        )

        X["es_multi_anfitrion"] = (
            df["calculated_host_listings_count"] > 1
        ).astype(int)

        X["estadia_larga"] = (
            df["minimum_nights"] >= 30
        ).astype(int)

        X["es_hotel"] = (
            df["room_type"] == "hotel room"
        ).astype(int)

    columnas = config["columnas_modelo"]

    faltantes = [
        c for c in columnas if c not in X.columns
    ]

    if faltantes:
        raise ValueError(
            f"Faltan variables del modelo: {faltantes}"
        )

    return X[columnas]


# ============================================================
# 5. PREPARAR ENTRADA SIMPLIFICADA DEL USUARIO
# ============================================================

def preparar_entrada_clasificacion(
    df,
    barrio,
    tipo,
    capacidad,
    habitaciones,
    banos,
    precio,
    superhost=None,
    amenidades=None
):

    if not barrio or not tipo:
        raise ValueError(
            "Debes seleccionar barrio y tipo."
        )

    capacidad = int(capacidad)
    habitaciones = float(habitaciones)
    banos = float(banos)
    precio = float(precio)

    if not (
        1 <= capacidad <= 16
        and 0 <= habitaciones <= 10
        and 0 <= banos <= 8
        and precio > 0
    ):
        raise ValueError(
            "Revisa los valores ingresados."
        )

    # Buscar alojamientos comparables
    grupo = df[
        (df["neighbourhood_agrupado"] == barrio)
        & (df["room_type"] == tipo)
    ]

    segmento = "Barrio y tipo de alojamiento"

    if len(grupo) < 20:
        grupo = df[df["room_type"] == tipo]
        segmento = "Tipo de alojamiento"

    if len(grupo) < 20:
        grupo = df
        segmento = "Mercado general"

    if grupo.empty:
        raise ValueError(
            "No hay alojamientos de referencia."
        )

    # Variables numéricas utilizadas por 4b
    columnas_numericas = [
        "accommodates",
        "bedrooms",
        "beds",
        "bathrooms",
        "price",
        "minimum_nights",
        "maximum_nights",
        "availability_30",
        "availability_90",
        "availability_365",
        "host_is_superhost",
        "host_listings_count",
        "host_has_profile_pic",
        "host_identity_verified",
        "hosts_time_as_host_years",
        "hosts_time_as_host_months",
        "calculated_host_listings_count",
        "calculated_host_listings_count_entire_homes",
        "calculated_host_listings_count_private_rooms",
        "latitude",
        "longitude",
        "price_imputado"
    ]

    fila = {
        columna: mediana(grupo[columna])
        for columna in columnas_numericas
    }

    for columna in [
        "room_type",
        "property_type_agrupado",
        "neighbourhood_agrupado"
    ]:
        fila[columna] = str(moda(grupo[columna]))

    fila["amenities"] = moda(grupo["amenities"])

    # Guardar referencias para mostrarlas al usuario
    supuestos = fila.copy()

    # Reemplazar con las entradas reales del formulario
    fila.update({
        "neighbourhood_agrupado": barrio,
        "room_type": tipo,
        "accommodates": capacidad,
        "bedrooms": habitaciones,
        "bathrooms": banos,
        "price": precio,
        "price_imputado": 0
    })

    if superhost is not None:
        fila["host_is_superhost"] = int(superhost)

    if amenidades is not None:
        fila["amenities"] = json.dumps(
            list(amenidades)
        )

    # Retirar de los supuestos los valores ingresados
    columnas_ingresadas = [
        "neighbourhood_agrupado",
        "room_type",
        "accommodates",
        "bedrooms",
        "bathrooms",
        "price",
        "price_imputado"
    ]

    if superhost is not None:
        columnas_ingresadas.append("host_is_superhost")

    if amenidades is not None:
        columnas_ingresadas.append("amenities")

    for columna in columnas_ingresadas:
        supuestos.pop(columna, None)

    return (
        pd.DataFrame([fila]),
        supuestos,
        segmento,
        len(grupo)
    )


# ============================================================
# 6. GENERAR PREDICCIÓN
# ============================================================

def predecir_recomendacion(entrada):

    modelo, preprocesador, config = cargar_clasificador()

    X = construir_features_4b(entrada, config)

    X_transformado = preprocesador.transform(X)
    X_transformado = X_transformado.astype("float32")

    probabilidad = float(
        modelo.predict(
            X_transformado,
            verbose=0
        ).reshape(-1)[0]
    )

    umbral = float(config["umbral_decision"])

    return {
        "probabilidad": probabilidad,
        "umbral": umbral,
        "recomendado": probabilidad >= umbral,
        "metricas_test": config["metricas_test"],
        "umbrales_etiqueta": config["umbrales_etiqueta"]
    }
