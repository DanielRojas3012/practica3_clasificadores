"""
clasificadores.py — Clasificadores implementados DESDE CERO con NumPy.

  - DistanciaMinima : asigna la clase cuyo centroide (vector promedio) está más cerca.
  - KNN             : asigna la clase mayoritaria entre los k vecinos más cercanos.
                      1-NN es KNN con k = 1.

Heredan de BaseEstimator y ClassifierMixin de scikit-learn SOLO para poder usarlos en
Pipeline, cross_val_score y GridSearchCV. Toda la lógica de entrenar y predecir es propia.
"""
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin


def distancias(A, B, metrica="euclidiana"):
    """
    Matriz de distancias entre cada fila de A (m×d) y cada fila de B (n×d) -> (m×n).
    euclidiana: sqrt(Σ (a_i - b_i)^2)    manhattan: Σ |a_i - b_i|
    """
    if metrica == "euclidiana":
        # ||a - b||^2 = ||a||^2 + ||b||^2 - 2 a·b   (vectorizado, sin ciclos)
        d2 = (A ** 2).sum(1)[:, None] + (B ** 2).sum(1)[None, :] - 2 * A @ B.T
        return np.sqrt(np.maximum(d2, 0))          # max(…,0) evita -0.0000001 por redondeo
    if metrica == "manhattan":
        return np.abs(A[:, None, :] - B[None, :, :]).sum(2)
    raise ValueError("metrica debe ser 'euclidiana' o 'manhattan'")


class DistanciaMinima(BaseEstimator, ClassifierMixin):
    """
    Entrenar:  un centroide por clase  μ_c = promedio de los vectores de la clase c.   O(n·d)
    Predecir:  clase(x) = argmin_c ||x - μ_c||.                                         O(m·C·d)
    """

    def __init__(self, metrica="euclidiana"):
        self.metrica = metrica

    def fit(self, X, y):
        X, y = np.asarray(X, float), np.asarray(y)
        self.classes_ = np.unique(y)
        self.centroides_ = np.array([X[y == c].mean(axis=0) for c in self.classes_])
        return self

    def predict(self, X):
        D = distancias(np.asarray(X, float), self.centroides_, self.metrica)
        return self.classes_[D.argmin(axis=1)]


class KNN(BaseEstimator, ClassifierMixin):
    """
    Entrenar:  solo guarda los datos (aprendizaje "perezoso").                        O(1)
    Predecir:  distancia a TODOS los ejemplos de entrenamiento, toma los k más cercanos
               y vota. Con pesos='distancia' cada voto vale 1/distancia.              O(m·n·d)
    Empates en la votación: gana la clase del vecino más cercano entre las empatadas.
    """

    def __init__(self, k=5, metrica="euclidiana", pesos="uniforme"):
        self.k = k
        self.metrica = metrica
        self.pesos = pesos

    def fit(self, X, y):
        self.X_ = np.asarray(X, float)
        self.y_ = np.asarray(y)
        self.classes_, self.y_idx_ = np.unique(self.y_, return_inverse=True)
        return self

    def predict(self, X):
        X = np.asarray(X, float)
        k = min(self.k, len(self.X_))
        D = distancias(X, self.X_, self.metrica)                      # m × n
        vecinos = np.argsort(D, axis=1, kind="stable")[:, :k]       # índices de los k más cercanos
        pred = np.empty(len(X), dtype=self.classes_.dtype)
        for i in range(len(X)):
            clases_v = self.y_idx_[vecinos[i]]
            if self.pesos == "distancia":
                w = 1.0 / (D[i, vecinos[i]] + 1e-12)
            else:
                w = np.ones(k)
            votos = np.bincount(clases_v, weights=w, minlength=len(self.classes_))
            empatadas = np.flatnonzero(np.isclose(votos, votos.max()))
            if len(empatadas) == 1:
                pred[i] = self.classes_[empatadas[0]]
            else:                                                    # desempate: el más cercano
                for c in clases_v:
                    if c in empatadas:
                        pred[i] = self.classes_[c]
                        break
        return pred


def UnoNN(metrica="euclidiana"):
    """1-NN = K-NN con k = 1."""
    return KNN(k=1, metrica=metrica)
