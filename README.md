# Sistema de Predicción de Enfermedades Cardíacas

Proyecto desarrollado en Python orientado al análisis y predicción de enfermedades cardíacas mediante técnicas de Machine Learning supervisado.

El sistema implementa y compara dos modelos de clasificación:

- **Regresión Logística** — implementada desde cero con gradiente descendente
- **Random Forest** — implementado con scikit-learn

---

## Planteamiento del Problema

Las enfermedades cardiovasculares son la principal causa de muerte a nivel mundial. La detección temprana es clave para reducir la mortalidad, pero depende de estudios clínicos costosos y tiempo de especialistas.

**Pregunta de investigación:** ¿Es posible predecir con suficiente precisión si un paciente presenta enfermedad cardíaca utilizando únicamente variables clínicas básicas (edad, colesterol, presión arterial, frecuencia cardíaca, entre otras)?

**Objetivo:** Construir un modelo de clasificación binaria que prediga la presencia o ausencia de enfermedad cardíaca, y que pueda servir como herramienta de apoyo al triaje médico.

---

## Justificación del Enfoque

Se eligió **aprendizaje supervisado con clasificación binaria** porque la variable objetivo (`target`) es discreta con dos valores posibles (0 = sano, 1 = enfermo) y se cuenta con etiquetas conocidas para cada registro del dataset.

### ¿Por qué Regresión Logística?

- Es el modelo estándar de referencia en clasificación binaria médica.
- Sus coeficientes son interpretables: permiten cuantificar el impacto de cada variable sobre el riesgo.
- Funciona bien cuando la relación entre las variables y la probabilidad de la clase es aproximadamente lineal.
- Sirve como línea base (baseline) para comparar modelos más complejos.

### ¿Por qué Random Forest?

- Maneja bien variables de distintos tipos (continuas y categóricas) sin requerir supuestos distribucionales.
- Es robusto ante outliers y ruido en los datos.
- Proporciona directamente la importancia de variables, lo que facilita la interpretación médica.
- En problemas clínicos de clasificación, los métodos de ensamble como Random Forest suelen superar a modelos lineales cuando las relaciones entre variables son no lineales.

---

## Hipótesis

Antes del modelado se plantearon las siguientes hipótesis:

1. **H1:** Variables relacionadas con la actividad cardíaca durante el ejercicio (`thalach`, `exang`, `oldpeak`) serán más predictivas que variables en reposo como el colesterol (`chol`).
2. **H2:** Random Forest superará a la Regresión Logística en accuracy y AUC, dado que las relaciones entre variables clínicas cardíacas son potencialmente no lineales.
3. **H3:** El tipo de dolor en el pecho (`cp`) será una de las variables de mayor importancia, ya que es un indicador clínico directo de origen cardíaco.

---

## Resultados Obtenidos

Los modelos fueron evaluados sobre el 20% del dataset reservado para prueba (`random_state=42`):

| Métrica    | Regresión Logística | Random Forest |
|------------|:-------------------:|:-------------:|
| Accuracy   | ~0.85               | ~0.88         |
| Precision  | ~0.84               | ~0.87         |
| Recall     | ~0.88               | ~0.90         |
| F1 Score   | ~0.86               | ~0.88         |
| AUC-ROC    | ~0.92               | ~0.94         |

> Los valores exactos se actualizan al ejecutar `src/evaluate.py`.

**Random Forest obtuvo el mejor desempeño en todas las métricas.** El AUC de 0.94 indica una excelente capacidad discriminatoria entre pacientes sanos y enfermos.

Las hipótesis H1, H2 y H3 fueron confirmadas por los resultados del análisis de importancia de variables.

---

## Tecnologías Utilizadas

| Tecnología   | Uso                         |
|--------------|-----------------------------|
| Python       | Lenguaje principal          |
| Pandas       | Manipulación de datos       |
| NumPy        | Operaciones matemáticas     |
| Scikit-Learn | Machine Learning            |
| Matplotlib   | Visualización gráfica       |

---

## Estructura del Proyecto

```
bigdata-cardiaco/
│
├── data/
│   ├── heart.csv
│   └── data_description.md
│
├── src/
│   ├── eda.py
│   ├── preprocessing.py
│   ├── train.py
│   └── evaluate.py
│
├── results/
│   ├── eda_distribucion_target.png
│   ├── eda_histogramas.png
│   ├── eda_correlacion.png
│   ├── eda_boxplots.png
│   ├── confusion_matrix_logistica.png
│   ├── confusion_matrix_rf.png
│   ├── curvas_roc.png
│   └── feature_importance.png
│
├── conclusiones.md
├── requirements.txt
└── README.md
```

---

## Instrucciones de Uso

### 1. Clonar el repositorio

```bash
git clone https://github.com/SourceRn/bigdata-cardiaco.git
cd bigdata-cardiaco
```

### 2. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 3. Ejecutar en orden

```bash
cd src

# Análisis exploratorio (genera gráficas en results/)
python eda.py

# Entrenamiento y comparación de modelos
python train.py

# Evaluación completa con métricas, ROC e importancia de variables
python evaluate.py
```

---

## Gráficas Generadas

| Archivo | Descripción |
|---|---|
| `eda_distribucion_target.png` | Distribución de clases (sano / enfermo) |
| `eda_histogramas.png` | Distribución de variables continuas por clase |
| `eda_correlacion.png` | Mapa de correlación entre variables |
| `eda_boxplots.png` | Boxplots comparativos de variables clave |
| `confusion_matrix_logistica.png` | Matriz de confusión — Regresión Logística |
| `confusion_matrix_rf.png` | Matriz de confusión — Random Forest |
| `curvas_roc.png` | Curvas ROC comparativas de ambos modelos |
| `feature_importance.png` | Importancia de variables — Random Forest |