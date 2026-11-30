"""Completa entradas del modelo TEC
5 campos: neighbourhood_agrupado, room_type,
accommodates, bedrooms, bathrooms.
Los campos adicionales son SUPUESTOS basados en medianas/modas
"""
import pandas as pd

CAMPOS_VISIBLES = [
    "neighbourhood_agrupado", "room_type", "accommodates", "bedrooms", "bathrooms"
]
NUMERICOS_SUPUESTOS = [
    "beds", "minimum_nights", "availability_365",
    "estimated_occupancy_l365d", "number_of_reviews",
    "latitude", "longitude",
]
CATEGORICOS_SUPUESTOS = ["source", "property_type_agrupado"]


def _moda(serie):
    moda = serie.dropna().mode()
    if moda.empty:
        raise ValueError(f"No hay datos válidos para {serie.name}")
    return moda.iloc[0]


def preparar_entrada_simplificada(datos, barrio, tipo, huespedes, habitaciones, banos):
    """Retorna (entrada completa, supuestos, segmento_usado, n_referencias).

    Referencia en orden: barrio+tipo, tipo, base global. Se exige >= 20
    observaciones para usar un segmento y reducir valores muy inestables.
    Se usa la base completa del TEC, igual que el modelo original.
    """
    if not barrio or not tipo:
        raise ValueError("Selecciona barrio y tipo de habitación.")
    try:
        huespedes, habitaciones, banos = float(huespedes), float(habitaciones), float(banos)
    except (TypeError, ValueError):
        raise ValueError("Ingresa capacidad, habitaciones y baños válidos.") from None
    if not (1 <= huespedes <= 30 and 0 <= habitaciones <= 30 and 0 <= banos <= 30):
        raise ValueError("Revisa los rangos de capacidad, habitaciones y baños.")
    if habitaciones > huespedes:
        raise ValueError("Las habitaciones no pueden superar la capacidad de huéspedes en este formulario.")

    comparables = datos.loc[
        (datos["neighbourhood_agrupado"] == barrio) & (datos["room_type"] == tipo)
    ]
    etiqueta = "mismo barrio y tipo de alojamiento"
    if len(comparables) < 20:
        comparables = datos.loc[datos["room_type"] == tipo]
        etiqueta = "mismo tipo de alojamiento (barrio con pocos datos)"
    if len(comparables) < 20:
        comparables = datos
        etiqueta = "todos los alojamientos (segmento con pocos datos)"
    if comparables.empty:
        raise ValueError("No hay alojamientos disponibles para calcular referencias.")

    entrada = {
        "neighbourhood_agrupado": barrio,
        "room_type": tipo,
        "accommodates": int(huespedes),
        "bedrooms": habitaciones,
        "bathrooms": banos,
    }
    supuestos = {}
    for columna in NUMERICOS_SUPUESTOS:
        referencia = float(pd.to_numeric(comparables[columna], errors="coerce").median())
        if pd.isna(referencia):
            raise ValueError(f"No existe valor de referencia para {columna}.")
        if columna in {"beds", "minimum_nights", "availability_365", "estimated_occupancy_l365d", "number_of_reviews"}:
            referencia = int(round(referencia))
        entrada[columna] = referencia
        supuestos[columna] = referencia
    for columna in CATEGORICOS_SUPUESTOS + ["host_is_superhost"]:
        referencia = _moda(comparables[columna])
        if columna == "host_is_superhost":
            referencia = int(referencia)
        entrada[columna] = referencia
        supuestos[columna] = referencia

    # Sólo para la predicción de un alojamiento típico en ese segmento.

    return entrada, supuestos, etiqueta, len(comparables)
