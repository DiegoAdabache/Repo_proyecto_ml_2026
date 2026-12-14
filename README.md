# Predicción de reingreso hospitalario en pacientes con diabetes

Proyecto final de Aprendizaje de Máquina — ITAM, 2026.

## Descripción

El proyecto estima el riesgo de que un paciente con diabetes vuelva a hospitalizarse en **menos de 30 días** después del alta. El objetivo es que un hospital concentre el seguimiento posterior al alta (llamadas, citas tempranas, conciliación de medicamentos) en los pacientes de mayor riesgo.

- **Datos:** [Diabetes 130-US Hospitals for Years 1999–2008](https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008) (UCI). Después de la limpieza quedan 96,953 hospitalizaciones elegibles, con una tasa de reingreso temprano de 11.2 %.
- **Modelo final:** Explainable Boosting Machine (EBM) con 29 variables disponibles al momento del alta. Se eligió porque es interpretable por construcción y su desempeño queda muy cerca del gradient boosting.
- **Resultado en test** (evaluado una sola vez): AUC de 0.657. Si se atiende al 20 % de los pacientes con mayor riesgo, se detecta el 37.8 % de los reingresos, contra 34.4 % con una regla simple basada en hospitalizaciones previas.

La metodología, los resultados completos, el análisis de costo-beneficio, la auditoría de equidad y las limitaciones están en el reporte escrito del proyecto.

## Estructura

| Archivo | Contenido |
|---|---|
| `01_exploracion_preparación_datos.ipynb` | Descarga, limpieza, población elegible, ingeniería de variables y análisis exploratorio. |
| `02_regresion_logistica.ipynb` | Partición por paciente, indicadores de diagnóstico y regresión logística. |
| `03_random_forest.ipynb` | Random forest, calibración e importancia de variables. |
| `04_gradient_boosting_ensambles_riesgo.ipynb` | Gradient boosting, ensambles, calibración y niveles de riesgo. |
| `05_explainable_boosting_optimizado.ipynb` | Explainable Boosting Machine con búsqueda de hiperparámetros. |
| `06_mejoras_variables.ipynb` | Variables adicionales, revisión de fugas de información, momento de la predicción y variables redundantes. |
| `07_seleccion_modelo.ipynb` | Selección del modelo final con validación cruzada y comparación contra la línea base LACE. |
| `08_negocio_equidad_interpretacion.ipynb` | Costo-beneficio, auditoría de equidad e interpretación del modelo final. |
| `09_evaluacion_test.ipynb` | Evaluación final en el conjunto de test (una sola vez). |
| `10_anexo_modelos_alternativos.ipynb` | Anexo: CatBoost, red neuronal, ensambles y controles contra fugas. No usa el test. |
| `comun.py` | Variables del modelo, *early stopping* agrupado por paciente y clase `EBM`, compartidos por los notebooks. |
| `controles.py` | Revisiones automáticas contra fugas de información. |
| `particion/particion.csv` | Partición fija por paciente: entrenamiento 60 %, calibración 10 %, validación 10 % y test 20 %, con los 5 folds de validación cruzada. |
| `modelos/modelo_final.joblib` | Modelo final guardado por el notebook 07. |
| `resultados/` | Tablas y gráficas que generan los notebooks. |
| `requirements.txt` | Dependencias con versiones exactas. |

## Instrucciones de ejecución

### 1. Entorno

Se recomienda Python 3.12; los resultados se generaron con Python 3.12.4. Con otras versiones de scikit-learn algunos resultados pueden cambiar un poco.

```bash
python3.12 -m venv .venv
source .venv/bin/activate          # En Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Instalar `requirements.txt` aunque ya se tenga un entorno: los notebooks 05, 07, 08 y 09 necesitan `interpret`, y el 10 necesita `catboost` y `torch`.

### 2. Datos

No hay que descargar nada a mano. El notebook 01 descarga la base con `kagglehub` (conjunto `brandao/diabetes`) y genera la carpeta `data/`. La partición ya viene en `particion/particion.csv`.

### 3. Orden de ejecución

Abrir Jupyter desde la raíz del repositorio y ejecutar los notebooks **en orden numérico (01 → 10)** con *Restart & Run All*. Los tiempos son de la última corrida completa (alrededor de hora y media en total).

| Notebook | Necesita | Genera | Tiempo aproximado |
|---|---|---|---|
| 01 | — | `data/raw/` y `data/processed/diabetes_preparada.csv` | 1 min (más la descarga) |
| 02 | 01 | Indicadores de diagnóstico y `data/splits/*.csv` | 2 min |
| 03 | 01, 02 | Resultados del random forest | 15 min |
| 04 | 01 | Resultados del gradient boosting | 5 min |
| 05 | 01, 02 | Resultados del EBM | 25 min |
| 06 | 01 | Resultados de las variables y fugas | 15 min |
| 07 | 01, 02 | `modelos/modelo_final.joblib` y `resultados/seleccion_modelo/` | 25 min |
| 08 | 01, 02, 07 | `resultados/negocio_equidad/` | 1 min |
| 09 | 01, 02, 07 | `resultados/evaluacion_test/` | 1 min |
| 10 | 01, 07 | `resultados/modelos_alternativos/` | 12 min |

Notas:
- **El notebook 09 evalúa el conjunto de test.** Carga `modelos/modelo_final.joblib` tal cual, sin volver a entrenar, y no debe usarse para tomar decisiones sobre el modelo.
- **Para reproducir solo el resultado final** basta con correr 01, 02 y 09, porque el modelo final ya está guardado en el repositorio.
- **El notebook 04** trae fijos sus hiperparámetros; para repetir la búsqueda, poner `BUSCAR_HIPERPARAMETROS = True`.
