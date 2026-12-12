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
- `04_gradient_boosting_ensambles_riesgo.ipynb`: gradient boosting, comparación con los modelos anteriores, ensambles, calibración y niveles de riesgo. Introduce las variables V3 (historial del paciente dentro de la base).
- `05_explainable_boosting_optimizado.ipynb`: Explainable Boosting Machine (EBM) con búsqueda de hiperparámetros, calibración e interpretación de los efectos de cada variable.
- `06_mejoras_variables.ipynb`: variables V4 (códigos ICD-9 a 3 dígitos con *target encoding* e historial extendido), revisión de fuga de información por el orden de `encounter_id` y niveles de riesgo con cortes fijos.
- `particion/particion.csv`: partición oficial del equipo. Para cada `encounter_id` indica su conjunto (train, cal, val o test) y, en train, su fold de validación cruzada (`fold_cv`).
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

La partición y los folds están guardados en `particion/particion.csv` y todos los notebooks los leen de ahí. No se recalculan con `StratifiedGroupKFold` porque, con otra versión de scikit-learn, esa función produce una partición distinta.

Conjuntos de variables:

- **V1:** variables originales de la base.
- **V2:** V1 + variables derivadas (visitas previas, tasas por día, conteo de medicamentos, indicadores de diagnóstico).
- **V3:** V2 + historial del paciente dentro de la base (hospitalizaciones anteriores y si la anterior terminó en reingreso temprano).
- **V4:** V3 + códigos ICD-9 a 3 dígitos e historial extendido.

V3 y V4 suponen que `encounter_id` va en orden cronológico, lo cual no está documentado. Alrededor del 3 % de las hospitalizaciones tienen un orden sospechoso, y en esos casos las variables de historial pueden usar información del futuro (ver notebook 06). Por eso, la tabla reporta también el AUC sin esos casos.

## Resultados preliminares (conjunto de validación)

| Modelo | Variables | ROC-AUC | AUC sin casos de orden sospechoso | Average Precision | % de reingresos detectados con 20 % de capacidad |
|---|---|---|---|---|---|
| Regla simple: hospitalizaciones previas | — | 0.621 | — | 0.206 | 35.9 % |
| Regresión logística | V2 | 0.679 | — | 0.229 | 40.0 % |
| Random forest | V2 | 0.676 | — | 0.226 | 39.0 % |
| EBM optimizado con interacciones | V2 | 0.681 | — | 0.234 | 39.9 % |
| Gradient boosting | V2 | 0.689 | — | 0.244 | 40.8 % |
| Gradient boosting | V3 | 0.692 | 0.687 | 0.248 | 41.1 % |
| Gradient boosting | V4 | 0.695 | 0.691 | 0.247 | 42.2 % |
| Gradient boosting, promedio de 5 semillas | V4 | 0.697 | — | 0.250 | 42.6 % |

"—" en la columna "sin casos de orden sospechoso" significa que no aplica, porque el modelo no usa historial, o que no se calculó (promedio de 5 semillas).

- El gradient boosting supera a la logística en los cinco folds de validación cruzada y en validación (V2 y V3, con intervalos bootstrap que no incluyen 0).
- Los ensambles adicionales (promedios y stacking) no lo mejoran.
- La mejora de V4 sobre V3 es pequeña y sus intervalos bootstrap tocan el 0.
- El EBM es el modelo interpretable con mejor desempeño. Con las mismas variables (V2), detecta 0.9 puntos porcentuales menos reingresos que el gradient boosting con 20 % de capacidad.
- El conjunto de validación ya se consultó en varios notebooks, así que estas cifras son optimistas.
- El conjunto de test aún no se usa.

## Reproducibilidad

Se recomienda utilizar Python 3.12.

Instalar las dependencias con `pip install -r requirements.txt`.

Ejecutar los notebooks en orden numérico (01 → 06) con *Restart & Run All*. Dependencias entre notebooks:

- **01:** descarga la base mediante KaggleHub y genera `data/raw/diabetic_data.csv` y `data/processed/diabetes_preparada.csv`. Todos los demás dependen de él.
- **02:** agrega los indicadores de diagnóstico a `data/processed/diabetes_preparada.csv` y genera `data/splits/*.csv`. El 03 y el 05 leen esos archivos.
- **04 y 06:** solo necesitan el 01.

La partición (`particion/particion.csv`) ya viene en el repositorio y no hay que generarla.

Hiperparámetros:

- El notebook 04 trae fijos los hiperparámetros del gradient boosting. Para repetir la búsqueda, poner `BUSCAR_HIPERPARAMETROS = True`.
- El notebook 05 corre su búsqueda con Optuna cada vez que se ejecuta.

## Estado del proyecto

En desarrollo. Pendiente: elegir el modelo final y la regla de decisión, y hacer la evaluación final sobre el conjunto de test una sola vez.
