"""Visualizaciones reutilizables para la pestaña Pricing Insights (Airbnb New Orleans).
Las estadísticas de precios utilizan únicamente registros con price_imputado == 0.
"""
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

AZUL = "#2F6FED"
AZUL_CLARO = "#A9C8FA"
COLUMNA_BARRIO = "neighbourhood_agrupado"
COLUMNA_HABITACION = "room_type"


def cargar_datos(ruta_csv):
    """Carga el CSV del TEC y valida las columnas usadas en esta pestaña."""
    ruta = Path(ruta_csv)
    if not ruta.is_file():
        raise FileNotFoundError(f"No se encontró el CSV: {ruta.resolve()}")
    datos = pd.read_csv(ruta, low_memory=False)
    requeridas = {"price", "price_imputado", "accommodates", COLUMNA_BARRIO, COLUMNA_HABITACION}
    faltantes = sorted(requeridas.difference(datos.columns))
    if faltantes:
        raise ValueError(f"Faltan columnas en el CSV: {', '.join(faltantes)}")
    datos["price"] = pd.to_numeric(datos["price"], errors="coerce")
    datos["accommodates"] = pd.to_numeric(datos["accommodates"], errors="coerce")
    datos["price_imputado"] = pd.to_numeric(datos["price_imputado"], errors="coerce")
    return datos


def filtrar_datos(df, barrio=None, tipo_habitacion=None):
    """Retorna precios observados y, opcionalmente, filtra barrio y habitación."""
    datos = df.loc[(df["price_imputado"] == 0) & (df["price"] > 0)].copy()
    if barrio:
        datos = datos.loc[datos[COLUMNA_BARRIO] == barrio]
    if tipo_habitacion:
        datos = datos.loc[datos[COLUMNA_HABITACION] == tipo_habitacion]
    return datos


def indicadores(df):
    """Devuelve KPI calculados sobre precios observados con filtros aplicados."""
    return {
        "alojamientos": int(len(df)),
        "precio_mediano_usd": float(df["price"].median()) if not df.empty else None,
        "barrios": int(df[COLUMNA_BARRIO].nunique()),
        "tipos_habitacion": int(df[COLUMNA_HABITACION].nunique()),
    }


def _estilo(fig, titulo, eje_x=None, eje_y=None):
    fig.update_layout(
        title={"text": titulo, "font": {"size": 17}},
        template="plotly_white", paper_bgcolor="white", plot_bgcolor="white",
        font={"family": "Arial, sans-serif", "color": "#1E293B"},
        margin={"l": 40, "r": 20, "t": 65, "b": 55},
        height=400, showlegend=False,
    )
    fig.update_xaxes(title=eje_x, gridcolor="#E9EEF5")
    fig.update_yaxes(title=eje_y, gridcolor="#E9EEF5")
    return fig


def _sin_datos():
    fig = go.Figure()
    fig.add_annotation(text="No hay datos para los filtros seleccionados", x=0.5, y=0.5,
                       xref="paper", yref="paper", showarrow=False)
    fig.update_layout(template="plotly_white", height=400,
                      xaxis={"visible": False}, yaxis={"visible": False})
    return fig


def grafico_precio_barrio(df):
    """Precio mediano por barrio agrupado, sin imputaciones."""
    datos = df.dropna(subset=[COLUMNA_BARRIO, "price"])
    if datos.empty:
        return _sin_datos()
    resumen = (datos.groupby(COLUMNA_BARRIO, as_index=False)["price"]
               .median().sort_values("price", ascending=True))
    fig = px.bar(resumen, x="price", y=COLUMNA_BARRIO, orientation="h",
                 color_discrete_sequence=[AZUL_CLARO],
                 labels={"price": "Median nightly price (USD)", COLUMNA_BARRIO: "Neighborhood"})
    fig.update_traces(hovertemplate="%{y}<br>Median: $%{x:,.2f}<extra></extra>")
    return _estilo(fig, "Median Nightly Price by Neighborhood",
                   "Median nightly price (USD)", "Neighborhood")


def grafico_precio_capacidad(df):
    """Precio mediano según número de huéspedes."""
    datos = df.dropna(subset=["accommodates", "price"])
    datos = datos.loc[datos["accommodates"] > 0]
    if datos.empty:
        return _sin_datos()
    resumen = (datos.groupby("accommodates", as_index=False)["price"]
               .median().sort_values("accommodates"))
    resumen["huespedes"] = resumen["accommodates"].astype(int).astype(str)
    fig = px.bar(resumen, x="huespedes", y="price", color_discrete_sequence=[AZUL],
                 labels={"huespedes": "Guest capacity", "price": "Median nightly price (USD)"})
    fig.update_traces(hovertemplate="Guests: %{x}<br>Median: $%{y:,.2f}<extra></extra>")
    return _estilo(fig, "Median Nightly Price by Guest Capacity",
                   "Number of guests", "Median nightly price (USD)")


def grafico_precio_habitacion(df):
    """Distribución del precio por tipo de habitación; escala visual limitada a USD 800.

    Se conserva el conjunto completo de observaciones: no se recortan los datos.
    """
    datos = df.dropna(subset=[COLUMNA_HABITACION, "price"])
    if datos.empty:
        return _sin_datos()
    fig = px.box(datos, x=COLUMNA_HABITACION, y="price",
                 color_discrete_sequence=[AZUL_CLARO], points=False,
                 labels={COLUMNA_HABITACION: "Room type", "price": "Nightly price (USD)"})
    fig.update_yaxes(range=[0, 800])
    return _estilo(fig, "Nightly Price Distribution by Room Type",
                   "Room type", "Nightly price (USD)")
