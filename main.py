import os
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    ConfusionMatrixDisplay
)

# ==========================================
# CONFIGURACION DEL PROYECTO
# ==========================================

BASE = os.path.dirname(os.path.abspath(__file__))
ARCHIVO_DATOS = os.path.join(BASE, "datos_transporte.csv")
ARCHIVO_MODELO = os.path.join(BASE, "modelo_congestion.joblib")

np.random.seed(42)

# ==========================================
# 1. GENERACION DEL DATASET
# ==========================================

def generar_datos():

    rng = np.random.default_rng(42)

    n = 1800

    vias = [
        "Avenida Central",
        "Avenida Norte",
        "Avenida Sur",
        "Avenida Universitaria",
        "Corredor Industrial"
    ]

    dias = [
        "Lunes", "Martes", "Miercoles",
        "Jueves", "Viernes", "Sabado", "Domingo"
    ]

    climas = ["Soleado", "Nublado", "Lluvioso"]

    datos = pd.DataFrame({
        "via": rng.choice(vias, n),
        "hora": rng.integers(5, 23, n),
        "dia_semana": rng.choice(dias, n),
        "vehiculos_hora": rng.integers(100, 2001, n),
        "velocidad_promedio": rng.integers(5, 81, n),
        "capacidad_via": rng.integers(900, 2201, n),
        "clima": rng.choice(climas, n, p=[0.50, 0.30, 0.20]),
        "accidentes": rng.choice([0, 1], n, p=[0.90, 0.10])
    })

    # Calculo de un indice simulado de congestion
    lluvia = (datos["clima"] == "Lluvioso").astype(int)

    indice = (
        0.55 * (datos["vehiculos_hora"] / datos["capacidad_via"])
        + 0.35 * (1 - datos["velocidad_promedio"] / 80)
        + 0.07 * lluvia
        + 0.12 * datos["accidentes"]
        + rng.normal(0, 0.07, n)
    )

    datos["nivel_congestion"] = np.where(
        indice < 0.45,
        "Bajo",
        np.where(indice < 0.80, "Moderado", "Alto")
    )

    datos.to_csv(ARCHIVO_DATOS, index=False, encoding="utf-8-sig")

    print("\nDataset generado correctamente.")
    print("Registros creados:", len(datos))
    print("\nDistribucion de clases:")
    print(datos["nivel_congestion"].value_counts())

    return datos

# ==========================================
# 2. ENTRENAMIENTO DEL MODELO
# ==========================================

def entrenar_modelo():

    print("\n====================================")
    print(" ENTRENAMIENTO DEL MODELO")
    print("====================================")

    if os.path.exists(ARCHIVO_DATOS):
        datos = pd.read_csv(ARCHIVO_DATOS)
    else:
        datos = generar_datos()

    X = datos.drop(columns=["nivel_congestion"])
    y = datos["nivel_congestion"]

    columnas_numericas = [
        "hora",
        "vehiculos_hora",
        "velocidad_promedio",
        "capacidad_via",
        "accidentes"
    ]

    columnas_categoricas = [
        "via",
        "dia_semana",
        "clima"
    ]

    preprocesador = ColumnTransformer([
        ("categoricas", OneHotEncoder(handle_unknown="ignore"),
         columnas_categoricas)
    ], remainder="passthrough")

    modelo = Pipeline([
        ("preparacion", preprocesador),
        ("arbol", DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=8,
            random_state=42
        ))
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    modelo.fit(X_train, y_train)

    predicciones = modelo.predict(X_test)

    precision = accuracy_score(y_test, predicciones)

    print("\nResultados de evaluacion:")
    print("Registros de entrenamiento:", len(X_train))
    print("Registros de prueba:", len(X_test))
    print(f"Precision (Accuracy): {precision:.2%}")

    print("\nInforme de clasificacion:")
    print(classification_report(y_test, predicciones))

    joblib.dump(modelo, ARCHIVO_MODELO)

    # Grafico de matriz de confusion
    ConfusionMatrixDisplay.from_predictions(
        y_test,
        predicciones,
        cmap="Blues"
    )

    plt.title("Matriz de confusion")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "matriz_confusion.png"))
    plt.close()

    # Grafico del arbol de decision
    nombres = modelo.named_steps["preparacion"].get_feature_names_out()

    plt.figure(figsize=(24, 12))

    plot_tree(
        modelo.named_steps["arbol"],
        feature_names=nombres,
        class_names=modelo.named_steps["arbol"].classes_,
        filled=True,
        rounded=True,
        fontsize=7
    )

    plt.title("Arbol de decision - Congestion vehicular")
    plt.tight_layout()
    plt.savefig(os.path.join(BASE, "arbol_decision.png"))
    plt.close()

    print("\nModelo guardado correctamente.")
    print("Graficos generados correctamente.")

    return modelo

# ==========================================
# 3. PREDICCION DE CONGESTION
# ==========================================

def predecir(modelo):

    print("\n====================================")
    print(" PREDICCION DE CONGESTION VEHICULAR")
    print("====================================")

    print("\nIngrese los datos del trafico:\n")

    vias = [
        "Avenida Central",
        "Avenida Norte",
        "Avenida Sur",
        "Avenida Universitaria",
        "Corredor Industrial"
    ]

    dias = [
        "Lunes", "Martes", "Miercoles",
        "Jueves", "Viernes", "Sabado", "Domingo"
    ]

    climas = ["Soleado", "Nublado", "Lluvioso"]

    for i, valor in enumerate(vias, 1):
        print(f"{i}. {valor}")

    via = vias[int(input("\nSeleccione la via (1-5): ")) - 1]

    hora = int(input("Hora (5 a 22): "))

    for i, valor in enumerate(dias, 1):
        print(f"{i}. {valor}")

    dia = dias[int(input("Seleccione el dia (1-7): ")) - 1]

    vehiculos = int(input("Vehiculos por hora: "))
    velocidad = float(input("Velocidad promedio (km/h): "))
    capacidad = int(input("Capacidad de la via (vehiculos/hora): "))

    for i, valor in enumerate(climas, 1):
        print(f"{i}. {valor}")

    clima = climas[int(input("Seleccione el clima (1-3): ")) - 1]

    accidente = int(input("Hay accidentes? (1=Si, 0=No): "))

    nuevo_dato = pd.DataFrame([{
        "via": via,
        "hora": hora,
        "dia_semana": dia,
        "vehiculos_hora": vehiculos,
        "velocidad_promedio": velocidad,
        "capacidad_via": capacidad,
        "clima": clima,
        "accidentes": accidente
    }])

    resultado = modelo.predict(nuevo_dato)[0]

    print("\n====================================")
    print(" RESULTADO DE LA PREDICCION")
    print("====================================")
    print("Via:", via)
    print("Nivel de congestion:", resultado.upper())

    probabilidades = modelo.predict_proba(nuevo_dato)[0]

    print("\nProbabilidades estimadas:")

    for clase, probabilidad in zip(modelo.classes_, probabilidades):
        print(f"{clase}: {probabilidad:.2%}")

    print("\n====================================")

# ==========================================
# 4. PROGRAMA PRINCIPAL
# ==========================================

def main():

    print("\nSISTEMA INTELIGENTE DE CLASIFICACION")
    print("DE CONGESTION VEHICULAR")

    if not os.path.exists(ARCHIVO_DATOS):
        generar_datos()

    modelo = entrenar_modelo()

    while True:

        print("\nMENU PRINCIPAL")
        print("1. Predecir congestion vehicular")
        print("2. Salir")

        opcion = input("\nSeleccione una opcion: ")

        if opcion == "1":
            try:
                predecir(modelo)
            except (ValueError, IndexError):
                print("\nDato no valido. Intente nuevamente.")

        elif opcion == "2":
            print("\nGracias por utilizar el sistema.")
            break

        else:
            print("\nOpcion incorrecta.")

if __name__ == "__main__":
    main()
