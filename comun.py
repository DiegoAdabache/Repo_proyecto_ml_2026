"""Definiciones compartidas por los notebooks 02–07.

- Conjuntos de variables: V2 final (el que usan todos los modelos) y V2 completo (solo como referencia).
- Gradient boosting con early stopping agrupado por paciente (paso 10 del TODO).

Los notebooks se ejecutan desde la raíz del repositorio, así que basta con `from comun import ...`.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.model_selection import GroupShuffleSplit

# ---------------------------------------------------------------------------
# Variables
# ---------------------------------------------------------------------------
MEDICAMENTOS = ["metformin", "repaglinide", "nateglinide", "chlorpropamide", "glimepiride", "acetohexamide",
                "glipizide", "glyburide", "tolbutamide", "pioglitazone", "rosiglitazone", "acarbose", "miglitol",
                "troglitazone", "tolazamide", "insulin", "glyburide-metformin", "glipizide-metformin",
                "glimepiride-pioglitazone", "metformin-rosiglitazone", "metformin-pioglitazone"]

# Indicadores: si alguno de los tres diagnósticos cae en el grupo (los crea el notebook 02)
GRUPOS_DIAG = {"diag_diabetes": "Diabetes", "diag_circulatorio": "Circulatorio", "diag_respiratorio": "Respiratorio",
               "diag_digestivo": "Digestivo", "diag_genitourinario": "Genitourinario", "diag_neoplasia": "Neoplasias",
               "diag_infeccioso": "Infeccioso"}

# V2 completo (58 variables): el V2 original, antes de los pasos 8b y 15.
# Solo se usa como referencia en el notebook 06 (secciones 9, 9b y 11).
V2_COMPLETO_NUM = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient",
                   "number_emergency", "number_inpatient", "number_diagnoses",
                   "hospitalizacion_previa", "urgencias_previas", "proporcion_visitas_agudas", "laboratorios_por_dia",
                   "procedimientos_por_dia", "medicamentos_por_dia", "num_medicamentos_diabetes", "num_cambios_dosis"
                   ] + list(GRUPOS_DIAG)
V2_COMPLETO_CAT = ["age", "gender", "admission_type_id", "admission_source_id", "discharge_disposition_id",
                   "medical_specialty", "grupo_diag_1", "grupo_diag_2", "grupo_diag_3", "A1Cresult", "max_glu_serum",
                   "change", "diabetesMed"] + MEDICAMENTOS + ["grupo_hospitalizaciones_previas"]

# V2 final (29 variables): una variable por concepto y solo información disponible al alta.
# Salen (pasos 8b y 15): diagnósticos secundarios, sus indicadores y number_diagnoses; copias exactas
# (hospitalizacion_previa, grupo_hospitalizaciones_previas, urgencias_previas, diabetesMed); medicamentos
# con uso < 1 %; y casi copias (proporcion_visitas_agudas, procedimientos_por_dia).
MEDICAMENTOS_V2 = ["metformin", "repaglinide", "glimepiride", "glipizide", "glyburide", "pioglitazone",
                   "rosiglitazone", "insulin"]
V2_NUM = ["time_in_hospital", "num_lab_procedures", "num_procedures", "num_medications", "number_outpatient",
          "number_emergency", "number_inpatient", "laboratorios_por_dia", "medicamentos_por_dia",
          "num_medicamentos_diabetes", "num_cambios_dosis"]
V2_CAT = ["age", "gender", "admission_type_id", "admission_source_id", "discharge_disposition_id",
          "medical_specialty", "grupo_diag_1", "A1Cresult", "max_glu_serum", "change"] + MEDICAMENTOS_V2

assert len(V2_NUM) + len(V2_CAT) == 29
assert set(V2_NUM + V2_CAT) <= set(V2_COMPLETO_NUM + V2_COMPLETO_CAT)


# ---------------------------------------------------------------------------
# Early stopping agrupado por paciente
# ---------------------------------------------------------------------------
class EarlyStoppingPorPaciente(ClassifierMixin, BaseEstimator):
    """Envuelve un Pipeline cuyo último paso es un HistGradientBoostingClassifier.

    `HistGradientBoostingClassifier(validation_fraction=0.1)` aparta el 10 % al azar por hospitalización, así
    que un mismo paciente puede quedar en los dos lados. Aquí se aparta el 10 % de los *pacientes* y se le pasa
    al modelo con `fit(X_val=..., y_val=...)`. El preprocesamiento se ajusta con el 90 % restante.

    `pacientes` es una Serie con el `patient_nbr` de cada fila, con el mismo índice que los DataFrames que se
    pasan a `fit` (por ejemplo, `df["patient_nbr"]`).
    """

    def __init__(self, pipeline, pacientes, fraccion=0.1):
        self.pipeline = pipeline
        self.pacientes = pacientes
        self.fraccion = fraccion

    def fit(self, X, y):
        y = np.asarray(y)
        grupos = self.pacientes.loc[X.index].to_numpy()
        self.pipeline_ = clone(self.pipeline)
        modelo = self.pipeline_[-1]
        semilla = modelo.get_params().get("random_state", 0)
        a, b = next(GroupShuffleSplit(n_splits=1, test_size=self.fraccion, random_state=semilla).split(X, y, grupos))
        prep = self.pipeline_[:-1]
        Xa = prep.fit_transform(X.iloc[a], y[a])
        Xb = prep.transform(X.iloc[b])
        modelo.set_params(early_stopping=True)
        modelo.fit(Xa, y[a], X_val=Xb, y_val=y[b])
        self.classes_ = modelo.classes_
        self.n_iter_ = modelo.n_iter_
        return self

    def predict_proba(self, X):
        return self.pipeline_.predict_proba(X)

    def predict(self, X):
        return self.pipeline_.predict(X)


# ---------------------------------------------------------------------------
# EBM con las categorías como texto (notebooks 07 y 08)
# ---------------------------------------------------------------------------
class EBM:
    """Explainable Boosting Machine con las mismas variables que el gradient boosting.

    Convierte las variables categóricas a texto (los faltantes como "Sin registro") antes de ajustar y predecir.
    `n_jobs` se pasa al EBM de `interpret`.
    """

    def __init__(self, num, cat, n_jobs=4, **params):
        self.num, self.cat, self.n_jobs, self.params = list(num), list(cat), n_jobs, params

    def _x(self, d):
        return d[self.num + self.cat].assign(**{c: d[c].fillna("Sin registro").astype(str) for c in self.cat})

    def fit(self, X, y):
        from interpret.glassbox import ExplainableBoostingClassifier
        p = dict(self.params)
        bolsas = p.pop("outer_bags", 1)
        self.m = ExplainableBoostingClassifier(
            feature_types=["continuous"] * len(self.num) + ["nominal"] * len(self.cat),
            outer_bags=bolsas, validation_size=0.15 if bolsas > 1 else 0, early_stopping_rounds=0,
            n_jobs=self.n_jobs, **p).fit(self._x(X), y)
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(self._x(X))
