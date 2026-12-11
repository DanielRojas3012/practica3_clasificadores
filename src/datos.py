"""
datos.py — Los dos datasets de la práctica.

1. Sintético con RUIDO ESTRUCTURADO (3 clases):
   - 2 rasgos informativos: 3 nubes gaussianas con covarianzas distintas (una alargada y
     rotada, otra más dispersa): las clases se traslapan y no son esféricas.
   - 2 rasgos de ruido puro (no aportan información).
   - Ruido heterocedástico: la dispersión crece con la distancia al origen en el eje x.
   - 5% de etiquetas volteadas (errores de anotación) y 2% de outliers lejanos.
   "Estructurado" porque el ruido tiene forma (dirección, dependencia y tipos distintos),
   no es solo ruido blanco.

2. Benchmark real: Wine (UCI) — 178 vinos, 13 rasgos químicos numéricos, 3 clases (cultivares).
   Viene incluido en scikit-learn (sklearn.datasets.load_wine).
"""
import numpy as np
import pandas as pd
from sklearn.datasets import load_wine

SEMILLA = 42


def sintetico(n_por_clase=200, semilla=SEMILLA):
    rnd = np.random.default_rng(semilla)
    medias = [(0.0, 0.0), (2.5, 1.0), (1.0, 3.0)]
    angulo = np.deg2rad(35)
    R = np.array([[np.cos(angulo), -np.sin(angulo)], [np.sin(angulo), np.cos(angulo)]])
    covs = [np.array([[1.0, 0.0], [0.0, 0.3]]),                         # elíptica
            R @ np.array([[1.6, 0.0], [0.0, 0.25]]) @ R.T,              # alargada y rotada
            np.array([[0.6, 0.0], [0.0, 0.6]])]                         # esférica
    X, y = [], []
    for c, (m, S) in enumerate(zip(medias, covs)):
        pts = rnd.multivariate_normal(m, S, n_por_clase)
        X.append(pts)
        y += [c] * n_por_clase
    X = np.vstack(X)
    y = np.array(y)
    # ruido heterocedástico: más dispersión vertical cuanto más a la derecha
    X[:, 1] += rnd.normal(0, 0.15 + 0.15 * np.abs(X[:, 0]))
    # 2 rasgos de puro ruido con escalas distintas
    ruido = np.column_stack([rnd.normal(0, 1, len(X)), rnd.normal(0, 3, len(X))])
    X = np.column_stack([X, ruido])
    # 5% de etiquetas volteadas
    idx = rnd.choice(len(y), int(0.05 * len(y)), replace=False)
    y[idx] = (y[idx] + rnd.integers(1, 3, len(idx))) % 3
    # 2% de outliers lejanos
    idx_o = rnd.choice(len(y), int(0.02 * len(y)), replace=False)
    X[idx_o, :2] += rnd.normal(0, 6, (len(idx_o), 2))
    columnas = ["x1", "x2", "ruido_1", "ruido_2"]
    return pd.DataFrame(X, columns=columnas), pd.Series(y, name="clase"), {
        "etiquetas_volteadas": len(idx), "outliers": len(idx_o)}


def wine():
    d = load_wine(as_frame=True)
    return d.data, d.target.rename("clase")


def cargar(nombre):
    if nombre == "sintetico":
        X, y, _ = sintetico()
        return X, y
    return wine()
