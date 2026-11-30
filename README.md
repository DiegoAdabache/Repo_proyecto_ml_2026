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

- `01_exploracion.ipynb`: comprensión y análisis exploratorio.
- `02_preparacion_datos.ipynb`: limpieza e ingeniería de variables.
- `03_regresion_logistica.ipynb`: modelos benchmark, validación cruzada, regularización y calibración.
- `resultados/`: tablas y gráficas de evaluación.
- `requirements.txt`: dependencias del proyecto.

## Metodología

Los datos se dividen por paciente en cuatro conjuntos independientes:

- Entrenamiento: 60 %.
- Calibración: 10 %.
- Validación: 10 %.
- Test: 20 %.

Se utiliza validación cruzada estratificada de cinco folds, agrupando las observaciones por paciente.

## Resultados preliminares

Las regresiones logísticas alcanzaron un ROC-AUC cercano a 0.68 y un Average Precision de 0.23 en validación.

Priorizando el 20 % de las hospitalizaciones con mayor riesgo estimado, el modelo identifica aproximadamente el 40 % de los reingresos tempranos observados.

## Reproducibilidad

Se recomienda utilizar Python 3.12.

Instalar las dependencias con `pip install -r requirements.txt`.

Ejecutar los notebooks en orden numérico. La base de datos se descarga mediante KaggleHub.

## Estado del proyecto

En desarrollo. Pendiente la construcción de modelos alternativos, interpretación de resultados y evaluación final sobre el conjunto de test.
