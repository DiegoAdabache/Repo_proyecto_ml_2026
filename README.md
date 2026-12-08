# Repo_proyecto_ml_2026
Repositorio para el proyecto de aprendizaje estadístico

# Predicción de reingreso hospitalario en pacientes con diabetes

Proyecto final de Aprendizaje de Máquina — ITAM, 2026.

## Objetivo

Desarrollar modelos de aprendizaje de máquina que permitan estimar el riesgo de reingreso hospitalario temprano en pacientes con diabetes e identificar los factores asociados con dicho riesgo.

El proyecto tiene un enfoque de consultoría analítica y busca apoyar la asignación eficiente de recursos destinados al seguimiento posterior al alta hospitalaria.

## Base de datos

Diabetes 130-US Hospitals for Years 1999-2008.

- 101,766 hospitalizaciones originales.
- 71,518 pacientes distintos en la base original.
- 99,343 hospitalizaciones después de la limpieza.
- Tasa de reingreso temprano: 11.39 %.

Fuente: https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008

## Estructura del proyecto

- `01_exploracion_preparación_datos.ipynb`: descarga, limpieza, ingeniería de variables y análisis exploratorio.
- `02_regresion_logistica.ipynb`: partición por paciente, indicadores de diagnóstico, regresión logística (V1 y V2), validación cruzada, regularización y calibración.
- `03_random_forest.ipynb`: random forest con búsqueda de hiperparámetros, calibración e importancia de variables.
- `04_gradient_boosting_ensambles_riesgo.ipynb`: gradient boosting, comparación con los modelos anteriores, ensambles, calibración y niveles de riesgo.
- `resultados/`: tablas y gráficas de evaluación.
- `modelos/`: modelos entrenados.
- `requirements.txt`: dependencias del proyecto.

## Metodología

Los datos se dividen por paciente en cuatro conjuntos independientes:

- Entrenamiento: 60 %.
- Calibración: 10 %.
- Validación: 10 %.
- Test: 20 %.

Se utiliza validación cruzada estratificada de cinco folds, agrupando las observaciones por paciente.

## Resultados preliminares (conjunto de validación)

| Modelo | ROC-AUC | Average Precision | % de reingresos detectados con 20 % de capacidad |
|---|---|---|---|
| Regla simple: hospitalizaciones previas | 0.62 | 0.21 | 36 % |
| Regresión logística V2 | 0.68 | 0.23 | 40 % |
| Random forest V2 | 0.68 | 0.23 | 39 % |
| Gradient boosting V3 | 0.69 | 0.25 | 41 % |

El gradient boosting supera a la logística en los cinco folds de validación cruzada y en validación. Los ensambles adicionales (promedios y stacking) no lo mejoran. El conjunto de test aún no se usa.

## Reproducibilidad

Se recomienda utilizar Python 3.12.

Instalar las dependencias con `pip install -r requirements.txt`.

Ejecutar los notebooks en orden numérico (01 → 04) con *Restart & Run All*. La base de datos se descarga mediante KaggleHub. El notebook 02 agrega los indicadores de diagnóstico a `data/processed/diabetes_preparada.csv`, y el 03 depende de ellos.

El notebook 04 trae fijos los hiperparámetros del gradient boosting. Para repetir la búsqueda, instalar `optuna` y poner `BUSCAR_HIPERPARAMETROS = True`.

## Estado del proyecto

En desarrollo. Pendiente: elegir el modelo final y la regla de decisión, y hacer la evaluación final sobre el conjunto de test una sola vez.
