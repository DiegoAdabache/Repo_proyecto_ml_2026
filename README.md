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
- `comun.py`: definiciones compartidas por los notebooks: las listas de variables (V2 final y V2 completo), el gradient boosting con *early stopping* agrupado por paciente y la clase `EBM` del modelo final.
- `06_mejoras_variables.ipynb`: variables V4 (códigos ICD-9 a 3 dígitos con *target encoding* e historial extendido), revisión de fuga de información por el orden de `encounter_id`, niveles de riesgo con cortes fijos, desempeño según el momento de la predicción, diagnósticos de trabajo, población elegible y variables redundantes.
- `07_seleccion_modelo.ipynb`: selección del modelo final con validación cruzada fuera de fold: nueva búsqueda de hiperparámetros, línea base LACE, reglas de decisión acordadas, confirmación en validación y modelo final guardado.
- `08_negocio_equidad_interpretacion.ipynb`: costo-beneficio para un hospital en EE. UU. con contratos de riesgo, auditoría de equidad (sexo, edad y raza) e interpretación del modelo final.
- `09_evaluacion_test.ipynb`: evaluación final del modelo en el conjunto de test, una sola vez, contra la regla simple y LACE.
- `10_anexo_modelos_alternativos.ipynb`: anexo posterior a la evaluación en test (no usa el test). Compara el modelo final contra CatBoost, una red neuronal con *embeddings* y promedios de modelos, y corre controles automáticos contra fugas.
- `controles.py`: revisiones automáticas contra fugas de información (partición, momento de cada variable, AUC por variable, etiquetas permutadas, validación adversaria y prueba temporal).
- `particion/particion.csv`: partición oficial del equipo. Para cada `encounter_id` indica su conjunto (train, cal, val o test) y, en train, su fold de validación cruzada (`fold_cv`).
- `resultados/`: tablas y gráficas de evaluación.
- `modelos/`: modelos entrenados. Solo `modelo_final.joblib` (el del notebook 07) está en git; los demás se regeneran al correr los notebooks.
- `requirements.txt`: dependencias del proyecto.

## Metodología

### Momento de la predicción

**La predicción se hace al alta.** En ese momento se deciden las intervenciones de seguimiento: llamada a las 48–72 horas, cita en los primeros 7 días y conciliación de medicamentos.

Al alta ya se conocen los datos de la estancia (días, laboratorios, procedimientos, medicamentos, cambios de dosis, HbA1c) y el destino al alta. Los diagnósticos son los de trabajo, porque la codificación ICD-9 final se hace días después.

Comparación con otros momentos (gradient boosting con V2 completo, conjunto de validación; notebook 06, sección 9):

| Momento | Variables | ROC-AUC | Average Precision | % de reingresos detectados con 20 % de capacidad |
|---|---|---|---|---|
| Regla simple: hospitalizaciones previas | 1 | 0.608 | 0.197 | 35.0 % |
| Al ingreso, sin diagnósticos | 12 | 0.631 | 0.200 | 34.7 % |
| Al ingreso, con diagnóstico principal | 13 | 0.641 | 0.203 | 35.4 % |
| Al alta, sin diagnósticos secundarios | 48 | 0.683 | 0.234 | 40.6 % |
| Al alta, con todo (V2 completo) | 58 | 0.686 | 0.235 | 40.2 % |
| **Al alta, V2 final** | 29 | 0.683 | 0.234 | 40.7 % |

- Al ingreso, el modelo casi no supera a la regla simple: la señal útil está en la estancia y en el destino al alta.
- Al alta, los diagnósticos secundarios aportan poco (−0.003 de AUC en validación y −0.0005 en validación cruzada), así que depender de diagnósticos de trabajo cuesta poco.

Supuestos:

- El destino al alta y el resultado de HbA1c se conocen antes de que el paciente se vaya.
- El diagnóstico principal de trabajo se conoce al momento del alta.
- Para usar el modelo, el hospital tiene que entregar estos datos en el momento del alta.

**Diagnósticos.** En la base vienen de la codificación ICD-9 final, que se hace días después del alta; al alta solo existen los diagnósticos de trabajo. Por eso **el modelo principal usa solo el diagnóstico principal** (notebook 06, sección 9b):

| Gradient boosting con V2 completo, validación | ROC-AUC | % de reingresos detectados con 20 % de capacidad |
|---|---|---|
| Con todos los diagnósticos | 0.686 | 40.2 % |
| Solo diagnóstico principal | 0.683 | 40.6 % |
| Solo diagnóstico principal, con 20 % de diagnósticos equivocados (simulado) | 0.682 | 40.1 % |
| Sin diagnósticos | 0.679 | 39.5 % |

- Los diagnósticos secundarios, los indicadores de grupo y `number_diagnoses` aportan poco (en validación cruzada, −0.0005 de AUC) y dependen de la codificación final. El diagnóstico principal sí aporta: sin ningún diagnóstico el AUC baja 0.007.
- El modelo resiste errores en el diagnóstico principal, así que usar el diagnóstico de trabajo en lugar del codificado casi no debería importar.
- El cambio ya está aplicado en todos los notebooks (V2 final).

### Población elegible y objetivo

Decisiones del equipo sobre el destino al alta (`discharge_disposition_id`); evidencia en el notebook 06, sección 10:

- **Población elegible:** altas a casa (1, 6, 8), alta voluntaria (7), instituciones de cuidados (3, 4, 5, 22, 23, 24) y destino desconocido (18, 25). Son el 97.5 % de las altas. En las instituciones, el seguimiento se coordina con la institución.
- **Se excluyen los traslados** (2, 9, 10, 12, 15, 16, 17, 27, 28), igual que los fallecimientos y el hospicio. El notebook 01 aplica el filtro.
- **El modelo se entrena y se evalúa solo con altas elegibles**, y la capacidad se mide sobre ellas. Antes del filtro se comprobó que esto no cuesta desempeño: entrenar con todas las altas y evaluar en elegibles daba AUC 0.684 y 40.3 % detectado, contra 0.686 y 40.2 % entrenando solo con elegibles.
- **Destinos desconocidos:** se califican igual que los demás, pero antes de intervenir hay que verificar a dónde se fue el paciente. Son alrededor del 6 % de los pacientes marcados con 20 % de capacidad.

| Gradient boosting V2, validación (población elegible) | ROC-AUC | Average Precision | % de reingresos detectados con 20 % de capacidad |
|---|---|---|---|
| Regla simple: hospitalizaciones previas | 0.608 | 0.197 | 35.0 % |
| **Gradient boosting V2** | 0.683 | 0.234 | 40.7 % |
| Sensibilidad: sin contar reingresos potencialmente planeados (mismo modelo) | 0.674 | 0.214 | 39.5 % |
| Sensibilidad: reentrenado sin reingresos potencialmente planeados | 0.677 | 0.214 | 40.3 % |
| Solo destinos desconocidos (501 altas, 58 reingresos) | 0.675 (IC 95 % 0.573–0.749) | 0.264 | — |

- **Valor contra la regla simple:** con 20 % de capacidad, el modelo detecta 5.7 puntos porcentuales más reingresos (IC 95 % 2.9 a 8.2). El lift contra el azar es 2.03 y contra la regla, 1.16.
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
- **V2 (final, 29 variables):** la versión que usan todos los modelos, definida en `comun.py`. Una variable por concepto y solo información disponible al alta: datos de la admisión, estancia, laboratorios, medicamentos (los 8 con uso de al menos 1 %), destino al alta, diagnóstico principal y visitas del año previo. Se llegó a ella desde el V2 completo de 58 variables, quitando los diagnósticos secundarios (que no existen al alta), las copias exactas de otras variables, los medicamentos casi sin uso y dos variables casi idénticas a otras (notebook 06, secciones 9b y 11). Para el gradient boosting no cuesta desempeño; para el EBM cuesta 0.0015 de AUC, a cambio de una interpretación sin variables repetidas.
- **V3:** V2 + historial del paciente dentro de la base (hospitalizaciones anteriores y si la anterior terminó en reingreso temprano).
- **V4:** V3 + códigos ICD-9 a 3 dígitos e historial extendido.

V3 y V4 suponen que `encounter_id` va en orden cronológico, lo cual no está documentado. Alrededor del 3 % de las hospitalizaciones tienen un orden sospechoso, y en esos casos las variables de historial pueden usar información del futuro (ver notebook 06, sección 5). Por eso, la tabla reporta también el AUC sin esos casos.

**El modelo principal usa V2, sin historial.** Con todas las altas, V3 le gana a V2 (+0.005 de AUC en validación); sin las altas de orden sospechoso, la diferencia desaparece (+0.002, con un intervalo que incluye 0, y −0.0002 en promedio en validación cruzada). Además, el historial dentro de la base no es el que tendría el hospital en producción.

## Resultados preliminares (conjunto de validación)

| Modelo | Variables | ROC-AUC | AUC sin casos de orden sospechoso | Average Precision | % de reingresos detectados con 20 % de capacidad |
|---|---|---|---|---|---|
| Regla simple: hospitalizaciones previas | — | 0.608 | — | 0.197 | 35.0 % |
| Regresión logística | V2 | 0.671 | — | 0.217 | 39.6 % |
| Random forest | V2 | 0.674 | — | 0.222 | 38.5 % |
| EBM optimizado | V2 | 0.678 | — | 0.226 | 40.3 % |
| **Gradient boosting (modelo principal)** | V2 | 0.683 | 0.680 | 0.234 | 40.7 % |
| Gradient boosting (candidato) | V2 + código ICD-9 principal | 0.686 | — | 0.234 | 40.3 % |
| Gradient boosting (solo comparación: usa historial) | V3 | 0.688 | 0.683 | 0.242 | 40.9 % |
| Gradient boosting (solo comparación: usa historial) | V4 | 0.692 | 0.686 | 0.238 | 42.5 % |

"—" en la columna "sin casos de orden sospechoso" significa que no se calculó. Para los modelos sin historial esa columna solo sirve de referencia: V3 y V4 deben compararse contra el V2 en las mismas altas (0.680).

- El gradient boosting supera a la logística en los cinco folds de validación cruzada y en validación (V2 y V3, con intervalos bootstrap que no incluyen 0).
- Los ensambles adicionales (promedios y stacking) no lo mejoran.
- V2 + código ICD-9 principal le gana a V2 en los cinco folds de validación cruzada (AUC 0.675 contra 0.673), pero en validación su intervalo bootstrap incluye el 0 y detecta 0.4 puntos menos. Por ahora el modelo principal es V2; la decisión final se tomará con validación cruzada fuera de fold.
- El EBM es el modelo interpretable con mejor desempeño. Con las mismas variables (V2 final), detecta 0.4 puntos porcentuales menos reingresos que el gradient boosting con 20 % de capacidad (40.3 % contra 40.7 %), con AUC de 0.678 contra 0.683. La elección entre los dos se hará con validación cruzada fuera de fold (notebook 07).
- El conjunto de validación ya se consultó en varios notebooks, así que estas cifras son optimistas.
- El conjunto de test aún no se usa.

## Modelo final (notebook 07)

**Explainable Boosting Machine (EBM) con el V2 final de 29 variables.** Se eligió con validación cruzada fuera de fold (5 folds por paciente y 3 semillas) y reglas fijadas antes de ver los resultados:
- el código ICD-9 principal se acepta solo si gana en al menos 4 de 5 folds y agrega al menos 0.5 puntos de % detectado;
- se elige el EBM si queda a menos de 1 punto de % detectado del mejor gradient boosting.

| Fuera de fold (entrenamiento) | ROC-AUC | Average Precision | % de reingresos detectados con 20 % de capacidad |
|---|---|---|---|
| Gradient boosting V2 + código ICD-9 principal | 0.676 | 0.231 | 39.0 % |
| Gradient boosting V2 | 0.673 | 0.228 | 38.5 % |
| **EBM V2 (modelo final)** | 0.667 | 0.218 | 37.9 % |
| Regresión logística V2 | 0.661 | 0.216 | 37.5 % |
| Regla simple: hospitalizaciones previas | 0.609 | 0.197 | 34.5 % |
| LACE (aproximado) | 0.569 | 0.146 | 27.1 % |

- **El EBM quedó a 0.58 puntos del gradient boosting** en % detectado (IC 95 % −1.2 a +0.1), dentro del margen aceptado a cambio de un modelo interpretable por construcción. En AUC y AP sí es algo peor, con intervalos que no incluyen 0 (−0.007 de AUC y −0.010 de AP).
- **El código ICD-9 no se adopta:** gana en 3 de 5 folds y agrega 0.47 puntos, ambos por debajo de los umbrales.
- **Confirmación en validación (una sola vez):** AUC 0.675 y 39.9 % detectado. Detecta 4.8 puntos más que la regla simple (IC 95 % 2.4 a 7.3) y 14 puntos más que LACE (IC 10.7 a 17.5).
- **Semáforo con cortes fijos de calibración:** el nivel "Muy alto" (10 % de los pacientes) tiene 26 % de reingreso y concentra el 24 % de los reingresos.
- **LACE se aproxima con la base** (comorbilidades solo con el diagnóstico principal y visitas a urgencias del año previo); su mal desempeño se debe en parte a esas aproximaciones.

## Negocio, equidad e interpretación (notebook 08)

Cifras en validación con el modelo final; se confirmarán una sola vez en test.

**Costo-beneficio** para un hospital en EE. UU. con contratos de riesgo, que absorbe el costo de cada reingreso. Supuestos con fuente:
- costo del reingreso: $15,200 (HCUP/AHRQ, 2018);
- efectividad de la intervención: 18 % menos reingresos (Leppin et al., 2014; sensibilidad de 9 % a 30 %);
- costo de la intervención: $61 por alta (WSIPP; sensibilidad hasta $600).

| Por cada 10,000 altas elegibles, interviniendo al 20 % de mayor riesgo | Modelo final | Regla simple | Al azar |
|---|---|---|---|
| Reingresos detectados | 442 | 388 | 218 |
| Reingresos evitados (18 %) | 80 | 70 | 39 |
| Beneficio neto (caso base) | ~$1.09 M | ~$0.94 M | ~$0.47 M |

- **El programa es rentable si la intervención cuesta menos de ~$600 por alta.** El valor del modelo sobre la regla simple es de ~$147,000 por 10,000 altas (IC 95 % $71,000–221,000).
- **La capacidad óptima depende del costo de la intervención:** con $61 conviene intervenir a casi todos; con $200, al 70 %; con $400, al 28 %; con $600, al 9 %. El modelo vale más cuanto más cara o escasa es la intervención.
- **Con pago por servicio no conviene:** evitar reingresos reduce ingresos y la diabetes no es una condición del programa HRRP. El cliente natural son hospitales con contratos de riesgo.

**Equidad.** No hay diferencias importantes por sexo ni entre pacientes afroamericanos y caucásicos, y la calibración es buena en todos los grupos. En los mayores de 80 años el modelo distingue peor (AUC 0.61, 34 % detectado contra 38 % en total), así que conviene monitorearlos. Asiáticos e hispanos tienen intervalos demasiado amplios para concluir.

**Interpretación.**
- El factor principal son las **hospitalizaciones en el año previo**: el riesgo sube de forma casi continua con cada una, y es el motivo principal en el 67 % de los pacientes de riesgo "Muy alto".
- El segundo es el **destino al alta**, con más riesgo en las altas a rehabilitación y a otras instituciones. Parte del riesgo de rehabilitación son reingresos potencialmente planeados.
- Son asociaciones, no causas.

## Resultado final en test (notebook 09)

El conjunto de test (20 % de los pacientes) no se usó para ninguna decisión. Se evaluó **una sola vez**, con el modelo y los cortes guardados por el notebook 07, sin volver a entrenar ni ajustar nada.

| Test (19,393 altas) | ROC-AUC (IC 95 %) | Average Precision | % de reingresos detectados con 20 % de capacidad (IC 95 %) |
|---|---|---|---|
| **EBM V2 (modelo final)** | **0.657** (0.643–0.669) | 0.199 | **37.8 %** (35.7–39.8) |
| Regla simple: hospitalizaciones previas | 0.609 | 0.183 | 34.4 % |
| LACE (aproximado) | 0.572 | 0.146 | 26.8 % |

- **El modelo detecta 3.4 puntos más reingresos que la regla simple** (IC 95 % 1.7–5.1) y 11 puntos más que LACE (IC 8.5–13.0).
- **Test sale un poco peor que validación** (−0.018 de AUC), pero casi igual que la validación cruzada fuera de fold del 07 (AUC 0.667, 37.9 %). Validación era optimista porque se consultó muchas veces; la validación cruzada era la estimación honesta.
- **Está bien calibrado:** riesgo predicho promedio de 11.1 % contra 11.2 % observado.
- **El semáforo funciona con sus cortes fijos:** el nivel "Muy alto" (10 % de los pacientes) tiene 25 % de reingreso y concentra el 21 % de los reingresos.
- **Costo-beneficio (caso base, por 10,000 altas al 20 %):** ~$1.04 millones de beneficio neto; rentable si la intervención cuesta menos de ~$580 por alta; valor sobre la regla simple ~$106,000 (IC 95 % $53,000–157,000).
- **Equidad:** ningún grupo con diferencias confirmadas mayores a 5 puntos; en mayores de 80 el modelo distingue peor (AUC 0.61).

**Limitaciones:**
- No se midió la degradación con el tiempo ni la deriva de `medical_specialty`.
- LACE es una aproximación.
- La efectividad y los costos vienen de la literatura.
- Los datos son de 1999–2008: un hospital cliente tendría que validar el modelo con sus propios datos antes de usarlo.

## Anexo: otras familias de modelos (notebook 10)

Revisión de robustez hecha después de la evaluación en test; no usa el test ni cambia la decisión. Compara el EBM final contra otras familias de modelos con el criterio del 07 (% detectado fuera de fold):
- **CatBoost y una red neuronal con *embeddings*** quedan en el mismo nivel que el gradient boosting: ~1 punto de % detectado arriba del EBM.
- **Promediar gradient boosting, CatBoost y la red** es lo único que se separa un poco más: +1.8 puntos fuera de fold. En validación la diferencia no es significativa y se pierde la interpretabilidad, así que el EBM se mantiene.
- **Cinco familias de modelos quedan dentro de ~1 punto de AUC entre sí.** Todo indica que llegamos al límite de lo que permite la información de la base.
- **Los controles contra fugas de `controles.py` pasan todos.** Se pueden correr en cualquier notebook.
- **Prueba temporal aproximada:** entrenar con las altas más antiguas (según `encounter_id`) y predecir las más nuevas baja el AUC unas 0.013. Es una primera medida de la degradación con el tiempo.

## Reproducibilidad

Se recomienda utilizar Python 3.12. Los resultados del repositorio se generaron con Python 3.12.4 y las versiones exactas de `requirements.txt` (scikit-learn 1.9.1, interpret 0.7.8, optuna 5.1.0). Con otra versión de scikit-learn, algunos resultados cambian un poco.

Instalar las dependencias con `pip install -r requirements.txt`, también en un entorno que ya exista: los notebooks 05 y 07 necesitan `interpret`.

Ejecutar los notebooks en orden numérico (01 → 10) con *Restart & Run All*. Dependencias entre notebooks:

- **01:** descarga la base mediante KaggleHub y genera `data/raw/diabetic_data.csv` y `data/processed/diabetes_preparada.csv`. Todos los demás dependen de él.
- **02:** agrega los indicadores de diagnóstico a `data/processed/diabetes_preparada.csv` y genera `data/splits/*.csv`. El 03 y el 05 leen esos archivos.
- **04 y 06:** solo necesitan el 01.
- **07:** necesita el 01 y el 02. Guarda el modelo final en `modelos/modelo_final.joblib` y sus cortes en `resultados/seleccion_modelo/`.
- **08:** necesita el 01, el 02 y el 07 (carga `modelos/modelo_final.joblib`). Tarda unos 5 minutos.
- **09:** necesita el 01, el 02 y el 07. Evalúa test; no debe usarse para tomar decisiones sobre el modelo.
- **10:** necesita el 01 y lee los hiperparámetros del 07 (`resultados/seleccion_modelo/mejores_parametros.json`). Necesita además `catboost` y `torch`, y tarda unos 15 minutos. No usa el test.

`comun.py` define las variables, el *early stopping* agrupado y la clase `EBM` que usan los notebooks.

**Evaluación en test:** se carga `modelos/modelo_final.joblib` tal cual, sin volver a entrenar ni ajustar nada, para que test se evalúe exactamente con el modelo y los cortes elegidos.

La partición (`particion/particion.csv`) ya viene en el repositorio y no hay que generarla.

Hiperparámetros:

- El notebook 04 trae fijos los hiperparámetros del gradient boosting. Para repetir la búsqueda, poner `BUSCAR_HIPERPARAMETROS = True`.
- El notebook 05 corre su búsqueda con Optuna cada vez que se ejecuta (alrededor de una hora con `N_JOBS = 1`). Sus valores de referencia del notebook 04 están escritos a mano en la sección 5; si se vuelve a correr el 04, hay que actualizarlos.
- Los hiperparámetros del 04 se buscaron antes de excluir los traslados. La búsqueda con la población elegible y el V2 final está en el 07 (30 pruebas por gradient boosting y 20 para el EBM, unos 25 minutos); ahí la configuración del 04 siguió siendo la mejor para el HGB V2.

## Estado del proyecto

Modelo final elegido (EBM V2, notebook 07) y evaluado una sola vez en test (notebook 09).
