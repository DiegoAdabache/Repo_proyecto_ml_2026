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
- 96,953 hospitalizaciones elegibles después de la limpieza: se excluyen fallecimientos, hospicio y traslados (ver "Población elegible y objetivo").
- Tasa de reingreso temprano: 11.22 %.

Fuente: https://archive.ics.uci.edu/dataset/296/diabetes-130-us-hospitals-for-years-1999-2008

## Estructura del proyecto

- `01_exploracion_preparación_datos.ipynb`: descarga, limpieza, ingeniería de variables y análisis exploratorio.
- `02_regresion_logistica.ipynb`: partición por paciente, indicadores de diagnóstico, regresión logística (V1 y V2), validación cruzada, regularización y calibración.
- `03_random_forest.ipynb`: random forest con búsqueda de hiperparámetros, calibración e importancia de variables.
- `04_gradient_boosting_ensambles_riesgo.ipynb`: gradient boosting, comparación con los modelos anteriores, ensambles, calibración y niveles de riesgo. Introduce las variables V3 (historial del paciente dentro de la base), que se usan solo como comparación.
- `05_explainable_boosting_optimizado.ipynb`: Explainable Boosting Machine (EBM) con búsqueda de hiperparámetros, calibración e interpretación de los efectos de cada variable.
- `06_mejoras_variables.ipynb`: variables V4 (códigos ICD-9 a 3 dígitos con *target encoding* e historial extendido), revisión de fuga de información por el orden de `encounter_id`, niveles de riesgo con cortes fijos, desempeño según el momento de la predicción y población elegible.
- `particion/particion.csv`: partición oficial del equipo. Para cada `encounter_id` indica su conjunto (train, cal, val o test) y, en train, su fold de validación cruzada (`fold_cv`).
- `resultados/`: tablas y gráficas de evaluación.
- `modelos/`: modelos entrenados.
- `requirements.txt`: dependencias del proyecto.

## Metodología

### Momento de la predicción

**La predicción se hace al alta.** En ese momento se deciden las intervenciones de seguimiento: llamada a las 48–72 horas, cita en los primeros 7 días y conciliación de medicamentos.

Al alta ya se conocen los datos de la estancia (días, laboratorios, procedimientos, medicamentos, cambios de dosis, HbA1c) y el destino al alta. Los diagnósticos son los de trabajo, porque la codificación ICD-9 final se hace días después.

Comparación con otros momentos (gradient boosting V2, conjunto de validación; notebook 06, sección 9):

| Momento | Variables | ROC-AUC | Average Precision | % de reingresos detectados con 20 % de capacidad |
|---|---|---|---|---|
| Regla simple: hospitalizaciones previas | 1 | 0.608 | 0.197 | 35.0 % |
| Al ingreso, sin diagnósticos | 12 | 0.635 | 0.205 | 35.0 % |
| Al ingreso, con diagnóstico principal | 13 | 0.645 | 0.207 | 35.8 % |
| Al alta, sin diagnósticos secundarios | 48 | 0.686 | 0.237 | 40.9 % |
| **Al alta, con todo (V2)** | 58 | 0.686 | 0.237 | 40.2 % |

- Al ingreso, el modelo casi no supera a la regla simple: la señal útil está en la estancia y en el destino al alta.
- Al alta, los diagnósticos secundarios no aportan (mismo AUC con y sin ellos), así que depender de diagnósticos de trabajo cuesta poco.

Supuestos:

- El destino al alta y el resultado de HbA1c se conocen antes de que el paciente se vaya.
- El diagnóstico principal de trabajo se conoce al momento del alta.
- Para usar el modelo, el hospital tiene que entregar estos datos en el momento del alta.

**Diagnósticos.** En la base vienen de la codificación ICD-9 final, que se hace días después del alta; al alta solo existen los diagnósticos de trabajo. Por eso **el modelo principal usará solo el diagnóstico principal** (notebook 06, sección 9b):

| Gradient boosting V2, validación | ROC-AUC | % de reingresos detectados con 20 % de capacidad |
|---|---|---|
| Con todos los diagnósticos | 0.686 | 40.2 % |
| Solo diagnóstico principal | 0.686 | 40.9 % |
| Solo diagnóstico principal, con 20 % de diagnósticos equivocados (simulado) | 0.686 | 40.3 % |
| Sin diagnósticos | 0.682 | 39.6 % |

- Los diagnósticos secundarios, los indicadores de grupo y `number_diagnoses` no aportan, y dependen de la codificación final.
- El modelo resiste errores en el diagnóstico principal, así que usar el diagnóstico de trabajo en lugar del codificado casi no debería importar.
- El cambio de variables se aplicará a todos los notebooks junto con la limpieza de variables redundantes; las cifras de este README todavía usan V2 completo.

### Población elegible y objetivo

Decisiones del equipo sobre el destino al alta (`discharge_disposition_id`); evidencia en el notebook 06, sección 10:

- **Población elegible:** altas a casa (1, 6, 8), alta voluntaria (7), instituciones de cuidados (3, 4, 5, 22, 23, 24) y destino desconocido (18, 25). Son el 97.5 % de las altas. En las instituciones, el seguimiento se coordina con la institución.
- **Se excluyen los traslados** (2, 9, 10, 12, 15, 16, 17, 27, 28), igual que los fallecimientos y el hospicio. El notebook 01 aplica el filtro.
- **El modelo se entrena y se evalúa solo con altas elegibles**, y la capacidad se mide sobre ellas. Antes del filtro se comprobó que esto no cuesta desempeño: entrenar con todas las altas y evaluar en elegibles daba AUC 0.684 y 40.3 % detectado, contra 0.686 y 40.2 % entrenando solo con elegibles.
- **Destinos desconocidos:** se califican igual que los demás, pero antes de intervenir hay que verificar a dónde se fue el paciente. Son alrededor del 6 % de los pacientes marcados con 20 % de capacidad.

| Gradient boosting V2, validación (población elegible) | ROC-AUC | Average Precision | % de reingresos detectados con 20 % de capacidad |
|---|---|---|---|
| Regla simple: hospitalizaciones previas | 0.608 | 0.197 | 35.0 % |
| **Gradient boosting V2** | 0.686 | 0.237 | 40.2 % |
| Sensibilidad: sin contar reingresos potencialmente planeados (mismo modelo) | 0.677 | 0.217 | 38.9 % |
| Sensibilidad: reentrenado sin reingresos potencialmente planeados | 0.679 | 0.218 | 40.0 % |
| Solo destinos desconocidos (501 altas, 58 reingresos) | 0.691 (IC 95 % 0.597–0.763) | 0.267 | — |

- **Valor contra la regla simple:** con 20 % de capacidad, el modelo detecta 5.2 puntos porcentuales más reingresos (IC 95 % 2.4 a 7.8). El lift contra el azar es 2.01 y contra la regla, 1.15.
- **Reingresos potencialmente planeados:** el 4.4 % de los reingresos elegibles tiene como siguiente hospitalización una estancia de rehabilitación u otro cuidado posterior (ICD-9 V57/V58), sobre todo después de altas a rehabilitación (código 22). CMS no cuenta los reingresos planeados, pero sin fechas no se puede confirmar cuáles lo son, así que se mantienen en el objetivo y su exclusión se reporta solo como sensibilidad.
- **Identificar no es prevenir:** el % detectado mide a quién se le da seguimiento, no cuántos reingresos se evitan. El análisis financiero debe usar la efectividad de la intervención.

### Partición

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

V3 y V4 suponen que `encounter_id` va en orden cronológico, lo cual no está documentado. Alrededor del 3 % de las hospitalizaciones tienen un orden sospechoso, y en esos casos las variables de historial pueden usar información del futuro (ver notebook 06, sección 5). Por eso, la tabla reporta también el AUC sin esos casos.

**El modelo principal usa V2, sin historial.** Con todas las altas, V3 le gana a V2 (+0.006 de AUC en validación); sin las altas de orden sospechoso, la diferencia desaparece (+0.002, con un intervalo que incluye 0, y 0.000 en promedio en validación cruzada). Además, el historial dentro de la base no es el que tendría el hospital en producción.

## Resultados preliminares (conjunto de validación)

| Modelo | Variables | ROC-AUC | AUC sin casos de orden sospechoso | Average Precision | % de reingresos detectados con 20 % de capacidad |
|---|---|---|---|---|---|
| Regla simple: hospitalizaciones previas | — | 0.608 | — | 0.197 | 35.0 % |
| Regresión logística | V2 | 0.675 | — | 0.217 | 39.6 % |
| Random forest | V2 | 0.675 | — | 0.220 | 38.8 % |
| EBM optimizado con interacciones | V2 | 0.678 | — | 0.224 | 40.2 % |
| **Gradient boosting (modelo principal)** | V2 | 0.686 | 0.685 | 0.237 | 40.2 % |
| Gradient boosting (candidato) | V2 + ICD-9 | 0.689 | — | 0.241 | 41.3 % |
| Gradient boosting (solo comparación: usa historial) | V3 | 0.692 | 0.687 | 0.245 | 41.3 % |
| Gradient boosting (solo comparación: usa historial) | V4 | 0.692 | 0.686 | 0.243 | 41.6 % |

"—" en la columna "sin casos de orden sospechoso" significa que no se calculó. Para los modelos sin historial esa columna solo sirve de referencia: V3 y V4 deben compararse contra el V2 en las mismas altas (0.685).

- El gradient boosting supera a la logística en los cinco folds de validación cruzada y en validación (V2 y V3, con intervalos bootstrap que no incluyen 0).
- Los ensambles adicionales (promedios y stacking) no lo mejoran.
- V2 + ICD-9 le gana a V2 en los cinco folds de validación cruzada (AUC 0.676 contra 0.672), pero en validación su intervalo bootstrap incluye el 0. Por ahora el modelo principal es V2; la decisión final se tomará con validación cruzada fuera de fold.
- El EBM es el modelo interpretable con mejor desempeño. Con las mismas variables (V2), detecta el mismo % de reingresos que el gradient boosting con 20 % de capacidad, aunque con menor AUC y AP.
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
- El notebook 05 corre su búsqueda con Optuna cada vez que se ejecuta (alrededor de una hora con `N_JOBS = 1`). Sus valores de referencia del notebook 04 están escritos a mano en la sección 5; si se vuelve a correr el 04, hay que actualizarlos.
- Los hiperparámetros del 04 se buscaron antes de excluir los traslados; no se han vuelto a buscar con la población elegible.

## Estado del proyecto

En desarrollo. Pendiente: elegir el modelo final y la regla de decisión, y hacer la evaluación final sobre el conjunto de test una sola vez.
