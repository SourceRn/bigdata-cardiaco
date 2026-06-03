#INICIO DEL PROYECTO
#CONTADOR DE ERRORES: 0
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
#LIBRERIA PARA ELIMINAR EL USO DE RUTAS ABSOLUTAS
from pathlib import Path

#DEFINIMOS LA RUTA RELATIVA PARA CARGAR EL ARCHIVO CSV
def obtener_ruta_csv():
    ruta_actual     = Path(__file__).resolve()
    carpeta_src     = ruta_actual.parent
    carpeta_proyecto = carpeta_src.parent
    DATA_PATH       = carpeta_proyecto / "data" / "heart.csv"
    return DATA_PATH

#DEFINIMOS LA FUNCION DE CARGA DE DATOS
def cargar_Datos(ruta_cvs):
    df = pd.read_csv(ruta_cvs)
    return df

#DEFINIMOS LA FUNCIÓN PARA LIMPIAR LOS DATOS
def limpiar_datos(df):
    #ELIMINAMOS FILAS DUPLICADAS Y VALORES NULOS
    antes = len(df)
    df = df.drop_duplicates()
    df = df.dropna()
    despues = len(df)
    print(f"  Filas eliminadas (duplicados/nulos): {antes - despues}")
    return df

#DEFINIMOS LA FUNCION PARA DETECTAR Y MANEJAR OUTLIERS
def manejar_outliers(df):
    #APLICAMOS EL METODO IQR SOLO A VARIABLES CONTINUAS
    #LAS VARIABLES BINARIAS Y CATEGORICAS SE EXCLUYEN
    vars_continuas = ["age", "trestbps", "chol", "thalach", "oldpeak"]
    total_outliers = 0

    print("\n  Deteccion de outliers (metodo IQR):")
    for col in vars_continuas:
        Q1  = df[col].quantile(0.25)
        Q3  = df[col].quantile(0.75)
        IQR = Q3 - Q1

        #DEFINIMOS LOS LIMITES INFERIOR Y SUPERIOR
        limite_inf = Q1 - 1.5 * IQR
        limite_sup = Q3 + 1.5 * IQR

        #CONTAMOS CUANTOS OUTLIERS HAY EN ESTA VARIABLE
        mask_outliers = (df[col] < limite_inf) | (df[col] > limite_sup)
        n_outliers    = mask_outliers.sum()
        total_outliers += n_outliers

        print(f"    {col:<10}: {n_outliers:>3} outliers "
              f"(rango valido: [{limite_inf:.1f}, {limite_sup:.1f}])")

        #RECORTAMOS LOS VALORES FUERA DE RANGO AL LIMITE (CAPPING)
        #EN LUGAR DE ELIMINAR FILAS, PRESERVAMOS EL REGISTRO
        #Y SOLO AJUSTAMOS EL VALOR EXTREMO
        df[col] = df[col].clip(lower=limite_inf, upper=limite_sup)

    print(f"  Total de valores ajustados: {total_outliers}")
    print("  Estrategia aplicada: capping (recorte al limite IQR)")
    return df

#DEFINIMOS LA FUNCION PARA SEPARAR LOS DATOS DEL CSV
def separar_datos(df):
    #SEPARAMOS LAS VARIABLES EN [X] FEATURES Y [y] ETIQUETA OBJETIVO
    X = df.drop("target", axis=1)
    y = df["target"]
    return X, y

#DEFINIMOS METODO PARA DIVIDIR LOS DATOS EN ENTRENAMIENTO Y PRUEBA
def dividir_datos(X, y):
    #80% ENTRENAMIENTO | 20% PRUEBA
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42
    )
    return X_train, X_test, y_train, y_test

#DEFINIMOS LA FUNCION PARA NORMALIZAR LOS DATOS
def escalar_datos(X_train, X_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled  = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled, scaler

#DEFINIMOS LA FUNCION PRINCIPAL PARA PROCESAR LOS DATOS
def preparar_datos(ruta_cvs):
    #INCLUYE TODOS LOS PASOS: CARGA, LIMPIEZA, OUTLIERS, SPLIT Y ESCALADO
    df = cargar_Datos(ruta_cvs)

    print("Primeras filas del dataset:")
    print(df.head())

    print("\nInformacion general del dataset:")
    print(df.info())

    print("\n[1] Limpieza de datos:")
    df = limpiar_datos(df)

    print("\n[2] Manejo de outliers:")
    df = manejar_outliers(df)

    X, y                             = separar_datos(df)
    X_train, X_test, y_train, y_test = dividir_datos(X, y)
    X_train_scaled, X_test_scaled, scaler = escalar_datos(X_train, X_test)

    return X_train_scaled, X_test_scaled, y_train, y_test, scaler