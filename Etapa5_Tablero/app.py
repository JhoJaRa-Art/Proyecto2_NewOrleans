"""Airbnb New Orleans — Etapa 5: tablero
"""
from pathlib import Path

import pandas as pd
from dash import Dash, Input, Output, State, dcc, html

from componentes.graficas import (
    cargar_datos, filtrar_datos, indicadores,
    grafico_precio_barrio, grafico_precio_capacidad, grafico_precio_habitacion,
)
from componentes.prediccion_precio import cargar_modelo, predecir_precio
from componentes.prediccion_simplificada import preparar_entrada_simplificada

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


# Pestaña 1 — cinco entradas visibles; los otros diez campos se estiman
# con medianas/modas del grupo comparable de la base del TEC.
pestana_precio = html.Div([
    pregunta("What is the appropriate nightly price for this listing?",
             "Enter five property characteristics. Remaining model inputs are "
             "filled with representative values from comparable listings; "
             "the result is an indicative estimate, not a personalized quote."),
    html.Div([
        html.Div([
            html.H3("Property details", className="card-title"),
            html.P("Only five inputs are required.", className="card-subtitle"),
            html.Div([
                campo_opciones("Neighborhood", "pred-neighbourhood_agrupado", "neighbourhood_agrupado"),
                campo_opciones("Room type", "pred-room_type", "room_type"),
                campo_numero("Guest capacity", "pred-accommodates", 1, 30, 1),
                campo_numero("Bedrooms", "pred-bedrooms", 0, 30, 1),
                campo_numero("Bathrooms", "pred-bathrooms", 0, 30, 0.5),
            ], className="form-grid"),
            html.Br(),
            html.Button("Predict nightly price", id="boton-predecir", n_clicks=0,
                        className="action-button"),
        ], className="card"),
        html.Div([
            html.H3("Price estimation", className="card-title"),
            html.Div(id="pred-resultado", children="Complete the form to see a prediction.",
                     className="result-box"),
            html.P("Model: multiple_model_final (TEC), unchanged. Training includes imputed prices. "
                   "Prediction depends on segment-based assumptions and has limited precision.",
                   className="helper-text"),
        ], className="card"),
    ], className="chart-grid"),
])


# Pestaña 2 — los filtros afectan simultáneamente indicadores y figuras.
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


# Pestaña 3 — pendiente hasta recibir artefactos y contrato de variables de 4b.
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


@app.callback(
    Output("pred-resultado", "children"),
    Input("boton-predecir", "n_clicks"),
    State("pred-neighbourhood_agrupado", "value"),
    State("pred-room_type", "value"),
    State("pred-accommodates", "value"),
    State("pred-bedrooms", "value"),
    State("pred-bathrooms", "value"),
    prevent_initial_call=True,
)
def actualizar_prediccion(n_clicks, barrio, tipo, huespedes, habitaciones, banos):
    try:
        entrada, supuestos, segmento, n = preparar_entrada_simplificada(
            df, barrio, tipo, huespedes, habitaciones, banos
        )
        modelo = cargar_modelo()
        precio = predecir_precio(modelo, entrada)
        if not pd.notna(precio) or precio <= 0:
            return "No usable price estimate was returned. Review the inputs."
        detalles = ", ".join(f"{campo}: {valor}" for campo, valor in supuestos.items())
        return html.Div([
            html.Div(f"${precio:,.2f} USD", className="result-value"),
            html.Div("Indicative nightly price · model unchanged", className="result-caption"),
            html.P(f"Reference: {segmento} ({n} listings).", className="helper-text"),
            html.Details([
                html.Summary("View assumed values (not user-provided)"),
                html.P(detalles, className="helper-text"),
                html.P("Coordinates, occupancy, reviews and other attributes are "
                       "segment references, not facts about your specific property.",
                       className="helper-text"),
            ]),
        ])
    except (FileNotFoundError, ValueError, TypeError, KeyError) as error:
        return f"Unable to calculate prediction: {error}"
    except Exception:
        return "Prediction failed. Check model compatibility and server logs."


if __name__ == "__main__":
    app.run(debug=False, host="127.0.0.1", port=8050)
