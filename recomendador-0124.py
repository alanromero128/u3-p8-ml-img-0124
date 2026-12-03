import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import os
print("Alan Romero 0124 ")
print("NL 50")
# Ejercicio No 50: Segmentación de consumo eléctrico residencial
datos_electricidad = {
    "Medidor_ID": [f"MED-{i:03d}" for i in range(1, 13)],
    "Consumo_kWh_Mes": [110, 130, 100, 125, 1400, 1650, 1500, 1750, 420, 480, 400, 450],
    "Electrodomesticos": [4, 5, 3, 5, 22, 26, 24, 28, 11, 13, 10, 12],
    "Tarifa": ["Subsidiada", "Bajo Consumo", "Subsidiada", "Social", "DAC (Alto Consumo)", "Comercial", "DAC (Alto Consumo)", "Residencial Lujo", "Estándar", "Media", "Estándar", "Familiar"]
}
df = pd.DataFrame(datos_electricidad)
df.to_csv("datos/datos_electricidad.csv", index=False)
print("--- DATOS ORIGINALES DE ELECTRICIDAD ---")
print(df.head(6))

# Seleccionamos solo las variables numéricas para entrenar el modelo
X = df[["Consumo_kWh_Mes", "Electrodomesticos"]]

# Estandarizamos los datos (Media = 0, Desviación estándar = 1)
scaler = StandardScaler()
X_escalado = scaler.fit_transform(X)

### Paso 4: Entrenamiento del Modelo K-Means
# Definimos 3 grupos (clusters) de clientes
modelo_kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)

# Entrenamos el modelo y asignamos cada cliente a un grupo
df["Segmento"] = modelo_kmeans.fit_predict(X_escalado)

print("\n--- AGRUPADOS POR EL MODELO ---")
print(df[["Medidor_ID", "Consumo_kWh_Mes", "Electrodomesticos", "Segmento"]])

# Diccionario de recomendaciones estratégicas por segmento detectado
catalogo_recomendaciones = {
    0: "Ofertas Flash y Envíos Gratis en Panes solares Económicos",
    1: "Membresía VIP, Luz natural y mas barata ",
    2: "Descuentos 2x1 en KW, por cliente frecuente te regalamos KW"
}

# Mapeamos la recomendación según el segmento asignado
df["Producto_Recomendado"] = df["Segmento"].map(catalogo_recomendaciones)

print("\n--- SISTEMA DE RECOMENDACIÓN ACTIVO ---")
for _, fila in df.iterrows():
    print(f"Cliente {fila['Medidor_ID']} (Grupo {fila['Segmento']}) -> Recomendar: {fila['Producto_Recomendado']}")

plt.figure(figsize=(9, 6))
sns.scatterplot(
    data=df,
    x="Consumo_kWh_Mes",
    y="Electrodomesticos",
    hue="Segmento",
    palette="viridis",
    s=150
)

plt.title("Segmentación de Clientes para Recomendación de Productos", fontsize=14)
plt.xlabel("Frecuencia de Consumo (KWh al mes)", fontsize=11)
plt.ylabel(" electrodomesticos ", fontsize=11)
plt.legend(title="Clúster Asignado")
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.show()
print(" ALAN ROMERO 0124")
