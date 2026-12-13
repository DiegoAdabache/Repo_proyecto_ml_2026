"""
controles.py · Revisiones automáticas para detectar fugas de información y errores de planteamiento.

Cada función imprime un veredicto claro (✅ pasa / ⚠️ revisar) y devuelve una tabla con el detalle.
La idea es correrlas en cada notebook ANTES de creerle a un resultado.

Controles incluidos:
  1. verificar_particion      → ningún paciente en dos conjuntos o en dos folds; el test no se usa.
  2. verificar_registro       → cada variable declara CUÁNDO se conoce; nada posterior al alta ni historial dudoso.
  3. auc_por_variable         → una sola variable que predice "demasiado bien" suele ser una fuga.
  4. prueba_etiquetas_permutadas → si revolvemos la respuesta, el modelo debe quedar en AUC ≈ 0.5.
  5. validacion_adversaria    → un modelo no debe poder distinguir entrenamiento de validación.
  6. prueba_temporal          → ¿se sostiene el desempeño cuando predecimos hospitalizaciones "más nuevas"?
  7. brecha_cv_validacion     → si validación sale mucho mejor que la validación cruzada, algo está raro.
"""
import hashlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

OK, ALERTA = "✅", "⚠️"


# ---------------------------------------------------------------------------------------------
# 1. Partición
# ---------------------------------------------------------------------------------------------
def verificar_particion(df, particion, columna_paciente="patient_nbr"):
    """Revisa que la partición oficial (particion/particion.csv) esté bien aplicada.

    - Todas las hospitalizaciones tienen conjunto asignado y no hay encounter_id repetidos.
    - Ningún paciente aparece en dos conjuntos (train/cal/val/test).
    - Dentro de train, ningún paciente aparece en dos folds.
    - Imprime una "huella" (hash) de los encounter_id de test: si cambia entre corridas, alguien movió el test.
    """
    m = df[["encounter_id", columna_paciente]].merge(particion, on="encounter_id", how="left", validate="1:1")
    filas = []
    filas.append(("Todas las hospitalizaciones tienen conjunto", m["conjunto"].notna().all()))
    filas.append(("Sin encounter_id repetidos", not df["encounter_id"].duplicated().any()))
    conj_por_pac = m.groupby(columna_paciente)["conjunto"].nunique()
    filas.append(("Ningún paciente en dos conjuntos", (conj_por_pac <= 1).all()))
    tr = m[m["conjunto"] == "train"]
    fold_por_pac = tr.groupby(columna_paciente)["fold_cv"].nunique()
    filas.append(("Ningún paciente en dos folds de train", (fold_por_pac <= 1).all()))
    filas.append(("Folds 1–5 presentes en train", set(tr["fold_cv"].dropna().astype(int)) == {1, 2, 3, 4, 5}))
    huella = hashlib.sha256(",".join(map(str, sorted(m.loc[m["conjunto"] == "test", "encounter_id"]))).encode()).hexdigest()[:12]
    tabla = pd.DataFrame(filas, columns=["revisión", "pasa"])
    _veredicto(tabla["pasa"].all(), "Partición", f"huella del test: {huella} (no debe cambiar entre notebooks)")
    return tabla


# ---------------------------------------------------------------------------------------------
# 2. Registro de variables: ¿cuándo se conoce cada una?
# ---------------------------------------------------------------------------------------------
MOMENTOS_PERMITIDOS = {"ingreso", "estancia", "alta"}
MOMENTOS_PROHIBIDOS = {"post_alta", "historial_orden"}   # posterior al alta, o depende del orden de encounter_id


def verificar_registro(variables_usadas, registro):
    """`registro` es un dict {variable: momento}. Falla si una variable usada no está registrada
    o si su momento es posterior al alta o depende del orden dudoso de encounter_id."""
    filas = []
    for v in variables_usadas:
        momento = registro.get(v, "SIN REGISTRAR")
        filas.append((v, momento, momento in MOMENTOS_PERMITIDOS))
    tabla = pd.DataFrame(filas, columns=["variable", "momento", "permitida"])
    malas = tabla[~tabla["permitida"]]
    _veredicto(malas.empty, "Registro de variables",
               "todas se conocen a más tardar al alta" if malas.empty else f"revisar: {', '.join(malas['variable'])}")
    return tabla


# ---------------------------------------------------------------------------------------------
# 3. AUC de cada variable por sí sola
# ---------------------------------------------------------------------------------------------
def auc_por_variable(X, y, folds, umbral=0.65):
    """AUC que logra cada variable SOLA. Numéricas: la variable misma. Categóricas: tasa de reingreso
    de su categoría, calculada FUERA de fold (para que la variable no 'vea' su propia respuesta).
    Una variable sola con AUC > umbral merece revisión: en esta base ninguna debería acercarse al modelo completo."""
    y = np.asarray(y)
    filas = []
    for col in X.columns:
        x = X[col]
        if pd.api.types.is_numeric_dtype(x):
            s = x.fillna(x.median()).to_numpy(dtype=float)
        else:
            x = x.astype(str).fillna("NA")
            s = np.zeros(len(x))
            for a, b in folds:
                tasas = pd.Series(y[a]).groupby(x.iloc[a].to_numpy()).mean()
                s[b] = x.iloc[b].map(tasas).fillna(y[a].mean()).to_numpy()
        auc = roc_auc_score(y, s)
        filas.append((col, max(auc, 1 - auc)))
    tabla = pd.DataFrame(filas, columns=["variable", "AUC sola"]).sort_values("AUC sola", ascending=False)
    sospechosas = tabla[tabla["AUC sola"] > umbral]
    _veredicto(sospechosas.empty, "AUC por variable",
               f"la más alta es {tabla.iloc[0]['variable']} con {tabla.iloc[0]['AUC sola']:.3f}" if sospechosas.empty
               else f"revisar: {', '.join(sospechosas['variable'])}")
    return tabla.reset_index(drop=True)


# ---------------------------------------------------------------------------------------------
# 4. Etiquetas permutadas
# ---------------------------------------------------------------------------------------------
def prueba_etiquetas_permutadas(ajustar_predecir, X, y, folds, n_folds=2, semilla=0, tolerancia=0.02):
    """Revuelve la respuesta y corre el MISMO procedimiento (preprocesamiento + modelo).
    Si el AUC fuera de fold se aleja de 0.5, el procedimiento está filtrando información
    (por ejemplo, un target encoding o un escalamiento ajustado con todos los datos).

    `ajustar_predecir(X_entrenar, y_entrenar, X_evaluar)` debe devolver probabilidades."""
    rng = np.random.default_rng(semilla)
    y_perm = rng.permutation(np.asarray(y))
    aucs = []
    for a, b in folds[:n_folds]:
        p = ajustar_predecir(X.iloc[a], y_perm[a], X.iloc[b])
        aucs.append(roc_auc_score(y_perm[b], p))
    tabla = pd.DataFrame({"fold": range(1, len(aucs) + 1), "AUC con etiquetas revueltas": aucs})
    _veredicto(all(abs(a - 0.5) < tolerancia for a in aucs), "Etiquetas permutadas",
               f"AUC = {np.mean(aucs):.3f} (debe ser ≈ 0.5)")
    return tabla


# ---------------------------------------------------------------------------------------------
# 5. Validación adversaria
# ---------------------------------------------------------------------------------------------
def validacion_adversaria(X_a, X_b, nombre_a="train", nombre_b="val", semilla=0, umbral=0.55):
    """Entrena un modelo para distinguir si una fila viene de A o de B.
    Si la partición es al azar, no debería poder (AUC ≈ 0.5). Un AUC alto indica que los conjuntos
    son distintos (deriva en el tiempo, una partición mal hecha o una variable que delata el conjunto)."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.model_selection import cross_val_predict, StratifiedKFold
    Xa, Xb = X_a.copy(), X_b.copy()
    Z = pd.concat([Xa, Xb], ignore_index=True)
    for c in Z.columns:
        if not pd.api.types.is_numeric_dtype(Z[c]):
            Z[c] = Z[c].astype("category").cat.codes
    etiqueta = np.r_[np.zeros(len(Xa)), np.ones(len(Xb))]
    m = HistGradientBoostingClassifier(max_iter=200, random_state=semilla)
    p = cross_val_predict(m, Z, etiqueta, cv=StratifiedKFold(5, shuffle=True, random_state=semilla), method="predict_proba")[:, 1]
    auc = roc_auc_score(etiqueta, p)
    _veredicto(auc < umbral, "Validación adversaria", f"{nombre_a} vs {nombre_b}: AUC = {auc:.3f} (≈ 0.5 es lo esperado)")
    return auc


# ---------------------------------------------------------------------------------------------
# 6. Prueba temporal (aproximada con el orden de encounter_id)
# ---------------------------------------------------------------------------------------------
def prueba_temporal(ajustar_predecir, X, y, orden, proporcion_entrenar=0.8, semilla=0):
    """Compara dos evaluaciones con el MISMO tamaño de entrenamiento:
    (a) al azar y (b) entrenando con las hospitalizaciones más antiguas y evaluando con las más nuevas.
    Si (b) cae mucho, el modelo depende de patrones que cambian con el tiempo.
    Es informativa (no hay umbral de aprobación): sirve para reportar qué tan robusto es el modelo."""
    y = np.asarray(y)
    idx = np.argsort(np.asarray(orden), kind="stable")
    corte = int(len(idx) * proporcion_entrenar)
    viejo, nuevo = idx[:corte], idx[corte:]
    rng = np.random.default_rng(semilla)
    azar = rng.permutation(len(y))
    a_tr, a_ev = azar[:corte], azar[corte:]
    auc_t = roc_auc_score(y[nuevo], ajustar_predecir(X.iloc[viejo], y[viejo], X.iloc[nuevo]))
    auc_a = roc_auc_score(y[a_ev], ajustar_predecir(X.iloc[a_tr], y[a_tr], X.iloc[a_ev]))
    print(f"ℹ️  Prueba temporal: AUC al azar = {auc_a:.3f} · AUC prediciendo lo más nuevo = {auc_t:.3f} "
          f"(caída de {auc_a - auc_t:+.3f})")
    return pd.DataFrame({"evaluación": ["al azar", "lo más nuevo"], "AUC": [auc_a, auc_t]})


# ---------------------------------------------------------------------------------------------
# 7. Brecha entre validación cruzada y validación
# ---------------------------------------------------------------------------------------------
def brecha_cv_validacion(auc_cv, auc_val, tolerancia=0.03):
    """Si validación sale mucho MEJOR que la validación cruzada, sospechar (fuga o suerte).
    Si sale mucho PEOR, sospechar sobreajuste a los folds."""
    d = auc_val - auc_cv
    _veredicto(abs(d) < tolerancia, "Brecha CV vs validación", f"CV {auc_cv:.3f} · validación {auc_val:.3f} (Δ {d:+.3f})")
    return d


def _veredicto(pasa, nombre, detalle):
    print(f"{OK if pasa else ALERTA}  {nombre}: {detalle}")
