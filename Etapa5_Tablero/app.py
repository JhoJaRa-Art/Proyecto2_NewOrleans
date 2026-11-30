"""Airbnb New Orleans — Etapa 5. Applicacion
"""
from pathlib import Path

import pandas as pd
from dash import Dash, Input, Output, State, dcc, html

from componentes.graficas import (
    cargar_datos, filtrar_datos, indicadores,
    grafico_precio_barrio, grafico_precio_capacidad, grafico_precio_habitacion,)
from componentes.prediccion_precio import cargar_modelo, predecir_precio

BASE = Path(__file__).resolve().parent
RAIZ = BASE.parent
RUTA_DATOS = RAIZ / "Etapa2_Limpieza" / "resultados" / "airbnb_limpio_final.csv"

# No alteramos la metodología ni el modelo del TEC.
df = cargar_datos(RUTA_DATOS)
app = Dash(__name__, title="Airbnb New Orleans | Analytics")
server = app.server  # Para Gunicorn / Docker posteriormente.


def opciones(columna):
    valores = sorted(df[columna].dropna().astype(str).unique().tolist())
    return [{"label": str(v), "value": str(v)} for v in valores]


def kpi(titulo, identificador, descripcion):
    return html.Div([
        html.Div(titulo, className="kpi-label"),
        html.Div(id=identificador, className="kpi-value"),
        html.Div(descripcion, className="kpi-description"),
    ], className="card")


def pregunta(texto, instruccion):
    return html.Div([
        html.H2("Business Question"),
        html.P(texto),
        html.P(instruccion, style={"marginTop": "9px"}),
    ], className="business-question")


def campo_numero(etiqueta, id_campo, minimo=0, maximo=None, paso=1, valor=None):
    return html.Div([
        html.Label(etiqueta, htmlFor=id_campo),
        dcc.Input(id=id_campo, type="number", min=minimo, max=maximo,
                  step=paso, value=valor, debounce=True, style={"width": "100%"}),
    ], className="form-field")


def campo_opciones(etiqueta, id_campo, columna):
    return html.Div([
        html.Label(etiqueta, htmlFor=id_campo),
        dcc.Dropdown(id=id_campo, options=opciones(columna),
                     placeholder="Select an option", clearable=True),
    ], className="form-field")


# Pestaña 1 
nombres_numericos = [
    ("Guest capacity", "accommodates", 1, 30, 1),
    ("Bedrooms", "bedrooms", 0, 30, 1),
    ("Beds", "beds", 0, 60, 1),
    ("Bathrooms", "bathrooms", 0, 30, 0.5),
    ("Minimum nights", "minimum_nights", 1, None, 1),
    ("Availability (days/year)", "availability_365", 0, 365, 1),
    ("Estimated occupancy (days/year)", "estimated_occupancy_l365d", 0, 365, 1),
    ("Number of reviews", "number_of_reviews", 0, None, 1),
    ("Latitude", "latitude", -90, 90, 0.000001),
    ("Longitude", "longitude", -180, 180, 0.000001),
]

pestana_precio = html.Div([
    pregunta("What is the appropriate nightly price for this listing?",
             "Enter the listing characteristics and select Predict. All fields are required. "
             "Predictions are indicative, not guaranteed market prices."),
    html.Div([
        html.Div([
            html.H3("Property details", className="card-title"),
            html.P("Use actual listing characteristics. Availability and occupancy are not interchangeable.",
                   className="card-subtitle"),
            html.Div([
                campo_opciones("Source", "pred-source", "source"),
                campo_opciones("Room type", "pred-room_type", "room_type"),
                campo_opciones("Property type", "pred-property_type_agrupado", "property_type_agrupado"),
                campo_opciones("Neighborhood group", "pred-neighbourhood_agrupado", "neighbourhood_agrupado"),
                html.Div([
                    html.Label("Superhost status", htmlFor="pred-host_is_superhost"),
                    dcc.Dropdown(id="pred-host_is_superhost", options=[
                        {"label": "Yes", "value": 1}, {"label": "No", "value": 0}
                    ], placeholder="Select an option", clearable=True),
                ], className="form-field"),
                *[campo_numero(etiqueta, f"pred-{col}", minimo, maximo, paso)
                  for etiqueta, col, minimo, maximo, paso in nombres_numericos],
            ], className="form-grid"),
            html.Br(),
            html.Button("Predict nightly price", id="boton-predecir", n_clicks=0,
                        className="action-button"),
        ], className="card"),
        html.Div([
            html.H3("Price estimation", className="card-title"),
            html.Div(id="pred-resultado", children="Complete the form to see a prediction.",
                     className="result-box"),
            html.P("Model: multiple_model_final (TEC). Trained on a dataset that includes "
                   "imputed prices. Model accuracy is limited; interpret estimates cautiously.",
                   className="helper-text"),
        ], className="card"),
    ], className="chart-grid"),
])


# Pestaña 2
pestana_insights = html.Div([
    pregunta("Which listing characteristics are associated with nightly prices?",
             "Choose neighborhood and room type; indicators and all three charts update automatically. "
             "Price statistics exclude imputed prices."),
    html.Div([
        html.H3("Market filters", className="card-title"),
        html.Div([
            html.Div([
                html.Label("Neighborhood", className="filter-label"),
                dcc.Dropdown(id="filtro-barrio", options=opciones("neighbourhood_agrupado"),
                             placeholder="All neighborhoods", clearable=True),
            ]),
            html.Div([
                html.Label("Room type", className="filter-label"),
                dcc.Dropdown(id="filtro-habitacion", options=opciones("room_type"),
                             placeholder="All room types", clearable=True),
            ]),
        ], className="filter-grid"),
    ], className="card"),
    html.Div([
        kpi("Listings", "kpi-alojamientos", "Listings with observed prices"),
        kpi("Median nightly price", "kpi-mediana", "USD, selected subset"),
        kpi("Neighborhood groups", "kpi-barrios", "Groups under current filters"),
        kpi("Room types", "kpi-tipos", "Categories under current filters"),
    ], className="kpi-grid", style={"marginTop": "18px"}),
    html.Div([
        html.Div([dcc.Graph(id="grafico-barrio", config={"displayModeBar": False})],
                 className="card chart-card"),
        html.Div([dcc.Graph(id="grafico-capacidad", config={"displayModeBar": False})],
                 className="card chart-card"),
        html.Div([dcc.Graph(id="grafico-habitacion", config={"displayModeBar": False})],
                 className="card chart-card full-width"),
    ], className="chart-grid"),
    html.P("Charts describe associations, not causal effects. Outlying prices may exceed the displayed "
           "range of the room-type box plot.", className="helper-text"),
])


# Pestaña 3
pestana_clasificacion = html.Div([
    pregunta("Is this listing recommended?",
             "Classification will be activated after validating the neural-network model "
             "and its preprocessing files from Stage 4b."),
    html.Div([
        html.H3("Listing Recommendation", className="card-title"),
        html.P("The classification model is being finalized by the team. "
               "No simulated recommendation is displayed.", className="helper-text"),
        html.Div("Model integration pending", className="result-box"),
    ], className="card"),
])

app.layout = html.Div([
    html.Div([
        html.Div([
            html.H1("Airbnb New Orleans", className="dashboard-title"),
            html.P("Pricing & Listing Analytics Dashboard", className="dashboard-subtitle"),
        ]),
        html.Div("Market Intelligence", className="header-tag"),
    ], className="dashboard-header"),
    dcc.Tabs(id="tabs-negocio", value="precio", className="dashboard-tabs", children=[
        dcc.Tab(label="1. Price Prediction", value="precio", className="tab",
                selected_className="tab--selected", children=pestana_precio),
        dcc.Tab(label="2. Pricing Insights", value="insights", className="tab",
                selected_className="tab--selected", children=pestana_insights),
        dcc.Tab(label="3. Listing Recommendation", value="clasificacion", className="tab",
                selected_className="tab--selected", children=pestana_clasificacion),
    ]),
    html.Div("Airbnb New Orleans · Stage 5 Dashboard · Data: Inside Airbnb / TEC processed dataset",
             className="dashboard-footer"),
], className="dashboard-container")


@app.callback(
    Output("kpi-alojamientos", "children"),
    Output("kpi-mediana", "children"),
    Output("kpi-barrios", "children"),
    Output("kpi-tipos", "children"),
    Output("grafico-barrio", "figure"),
    Output("grafico-capacidad", "figure"),
    Output("grafico-habitacion", "figure"),
    Input("filtro-barrio", "value"),
    Input("filtro-habitacion", "value"),
)
def actualizar_insights(barrio, tipo_habitacion):
    datos = filtrar_datos(df, barrio=barrio, tipo_habitacion=tipo_habitacion)
    k = indicadores(datos)
    precio = f"${k['precio_mediano_usd']:,.2f}" if k["precio_mediano_usd"] is not None else "—"
    return (
        f"{k['alojamientos']:,}", precio, str(k["barrios"]), str(k["tipos_habitacion"]),
        grafico_precio_barrio(datos), grafico_precio_capacidad(datos),
        grafico_precio_habitacion(datos),
    )


categoricas = ["source", "room_type", "property_type_agrupado", "neighbourhood_agrupado"]
numericas = [n[1] for n in nombres_numericos] + ["host_is_superhost"]
orden_campos = categoricas + numericas


@app.callback(
    Output("pred-resultado", "children"),
    Input("boton-predecir", "n_clicks"),
    *[State(f"pred-{nombre}", "value") for nombre in orden_campos],
    prevent_initial_call=True,
)
def actualizar_prediccion(n_clicks, *valores):
    entrada = dict(zip(orden_campos, valores))
    faltantes = [nombre for nombre, valor in entrada.items() if valor is None or valor == ""]
    if faltantes:
        return f"Complete the required fields: {', '.join(faltantes)}"
    try:
        modelo = cargar_modelo()  # solo al solicitar una predicción
        precio = predecir_precio(modelo, entrada)
        if not pd.notna(precio) or precio <= 0:
            return "The model returned an invalid/non-positive price. Review the inputs; no usable estimate is available."
        return html.Div([
            html.Div(f"${precio:,.2f} USD", className="result-value"),
            html.Div("Estimated nightly price · interpret as an indicative estimate", className="result-caption"),
        ])
    except (FileNotFoundError, ValueError, TypeError, KeyError) as error:
        return f"Unable to calculate prediction: {error}"
    except Exception:
        return "The prediction could not be completed. Check model compatibility and server logs."


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=8050)
