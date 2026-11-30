
from pathlib import Path
import pandas as pd

from componentes.clasificacion import (
    cargar_clasificador,
    construir_features_4b,
    predecir_recomendacion
)

# 1. Cargar los artefactos del modelo
modelo, preprocesador, config = cargar_clasificador()

print("Modelo cargado correctamente")
print("Umbral:", config["umbral_decision"])

# 2. Cargar datos reales
BASE = Path(__file__).resolve().parent
RUTA_DATOS = BASE / "datos" / "airbnb_limpio_final.csv"

df = pd.read_csv(RUTA_DATOS, low_memory=False)

# 3. Seleccionar un alojamiento real
entrada = df.iloc[[0]].copy()

# 4. Comprobar las variables
X = construir_features_4b(entrada, config)

print("Variables del modelo:", X.shape[1])
print("Dimensiones transformadas:",
      preprocesador.transform(X).shape)

# 5. Realizar la predicción
resultado = predecir_recomendacion(entrada)

print("\nRESULTADO")
print("Probabilidad:", round(resultado["probabilidad"], 4))
print("Umbral:", resultado["umbral"])
print("Recomendado:", resultado["recomendado"])
