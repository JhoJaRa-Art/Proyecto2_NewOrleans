
FROM python:3.12-slim

# Directorio de trabajo del tablero
WORKDIR /app/Etapa5_Tablero

# Instalar dependencias
COPY Etapa5_Tablero/requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copiar el tablero completo
# Incluye app.py, componentes, datos, modelos y assets
COPY Etapa5_Tablero/ /app/Etapa5_Tablero/

# Copiar los artefactos de clasificación 4b
COPY ["Etapa4_ModelosPredictivos/Soportes 4b/artefactos_modelo/", "/app/Etapa4_ModelosPredictivos/Soportes 4b/artefactos_modelo/"]

# Puerto del dashboard
EXPOSE 8050

# Ejecutar Dash con Gunicorn
CMD ["gunicorn", "--bind", "0.0.0.0:8050", "app:server"]