# TODO del proyecto

Revisión de los notebooks 01–06. Las tareas están en orden de dependencia: cada fase usa lo que deja la anterior.

## Fase 0 · Reproducibilidad

- [x] **1. Completar `requirements.txt`.** Faltaban `interpret==0.7.8` y `optuna==5.1.0` (las versiones que imprime el notebook 05).
- [ ] **2. Fijar la partición.** Guardar en el repo los `encounter_id` de train, cal, val y test (por ejemplo, en `particion/`) y hacer que los notebooks 03–06 los lean. Hoy el 04 y el 06 recalculan la partición con `StratifiedGroupKFold`, y con otra versión de scikit-learn sale una partición distinta (comprobado con la 1.4.2).
- [ ] **3. Limpiar el notebook 01.** Quitar las celdas duplicadas (la segunda descarga de los datos y el borrado repetido de `edad_aprox`).
- [ ] **4. Actualizar el README.** Agregar los notebooks 05 y 06, la tabla con EBM, HGB V3 y HGB V4, y el orden de ejecución 01 → 06.

## Fase 1 · Definiciones (las decide el equipo)

- [ ] **5. Momento de la predicción.** Dejar escrito que se predice al alta y qué variables están disponibles en ese momento.
- [ ] **6. Objetivo y población elegible.** Revisar los destinos al alta 9, 12, 15, 22 y 28, con tasas de reingreso de 28 % a 67 % (posibles traslados o reingresos administrativos). Decidir si se excluyen, como hace CMS con los reingresos planeados. Definir además a quién le sirve la intervención: por ejemplo, ¿un alta a un asilo con enfermería es elegible?
- [ ] **7. Postura sobre el historial dentro de la base (V3/V4).** Depende del orden de `encounter_id`, que no está documentado (~3 % de casos en desorden). Propuesta: dejarlo fuera del modelo principal. Hoy el 05 lo excluye y el 04 y el 06 lo usan.
- [ ] **8. Diagnósticos.** La codificación ICD-9 final se hace después del alta. Medir cuánto cae el desempeño sin `diag_2` y `diag_3` y declarar el supuesto.

## Fase 2 · Evaluación honesta

- [ ] **9. Partición temporal.** Entrenar con el primer 60 % de `encounter_id` y evaluar con el último 20 %. Prueba preliminar: el AUC baja de 0.675 a 0.662.
- [ ] **10. Early stopping agrupado por paciente.** En el HGB, `validation_fraction=0.1` separa al azar. Hay que pasarle un conjunto de validación separado por paciente.
- [ ] **11. Elegir modelos con validación cruzada fuera de fold**, no con validación, que ya se consultó en 6 notebooks.
- [ ] **12. Notebook 02.** No elegir el umbral por F1 y evaluarlo en el mismo conjunto de validación; usar la métrica de capacidad.
- [ ] **13. Revisar la deriva.** `medical_specialty` vacía pasa de 40 % a 67 % a lo largo de la base. Revisar qué tanto dependen los modelos de "Sin registro".

## Fase 3 · Modelos

- [ ] **14. Línea base LACE** (días de estancia, tipo de admisión, comorbilidades, visitas a urgencias).
- [ ] **15. Quitar variables redundantes** en los modelos interpretables: `number_inpatient`, `hospitalizacion_previa`, `grupo_hospitalizaciones_previas` y `proporcion_visitas_agudas` miden lo mismo.
- [ ] **16. EBM con V2 + ICD-9 a 3 dígitos**, para compararlo de forma justa contra el HGB con las mismas variables.
- [ ] **17. Bootstrap por paciente de la diferencia EBM − HGB** (AUC, AP y % detectado al 20 %).

## Fase 4 · Negocio y riesgo

- [ ] **18. Análisis costo-beneficio.** Costo de la intervención, costo del reingreso y efectividad, con fuentes. Elegir la capacidad que maximiza el beneficio neto.
- [ ] **19. Equidad.** Calibración y % detectado por sexo, edad y raza.
- [ ] **20. Interpretación final.** Gráficas del EBM con nombres legibles y lectura de negocio de las 10 variables principales.

## Fase 5 · Cierre

- [ ] **21. Fijar el modelo, los cortes del semáforo y la capacidad. Evaluar test una sola vez**, en tres versiones: partición aleatoria, partición temporal y sin los casos en desorden.
