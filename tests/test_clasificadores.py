import os, sys
import numpy as np
import pytest
from sklearn.neighbors import KNeighborsClassifier, NearestCentroid
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from clasificadores import DistanciaMinima, KNN, UnoNN, distancias   # noqa: E402
from datos import sintetico, wine                                    # noqa: E402


@pytest.fixture(scope="module")
def datos():
    X, y = wine()
    X = StandardScaler().fit_transform(X)
    rnd = np.random.default_rng(0)
    idx = rnd.permutation(len(y))
    tr, te = idx[:120], idx[120:]
    return X[tr], y.values[tr], X[te], y.values[te]


def test_distancias_contra_numpy():
    A, B = np.random.default_rng(1).normal(size=(5, 3)), np.random.default_rng(2).normal(size=(4, 3))
    esperado = np.linalg.norm(A[:, None] - B[None], axis=2)
    assert np.allclose(distancias(A, B), esperado)
    assert np.allclose(distancias(A, B, "manhattan"), np.abs(A[:, None] - B[None]).sum(2))


def test_distancia_minima_ejemplo_a_mano():
    X = np.array([[0, 0], [0, 2], [10, 10], [10, 12]])
    y = np.array(["a", "a", "b", "b"])
    m = DistanciaMinima().fit(X, y)
    assert np.allclose(m.centroides_, [[0, 1], [10, 11]])
    assert list(m.predict([[1, 1], [9, 9]])) == ["a", "b"]


def test_distancia_minima_igual_a_sklearn(datos):
    Xtr, ytr, Xte, _ = datos
    assert (DistanciaMinima().fit(Xtr, ytr).predict(Xte) == NearestCentroid().fit(Xtr, ytr).predict(Xte)).all()


def test_1nn_memoriza_entrenamiento(datos):
    Xtr, ytr, _, _ = datos
    assert (UnoNN().fit(Xtr, ytr).predict(Xtr) == ytr).all()


@pytest.mark.parametrize("k", [1, 3, 5, 9])
def test_knn_igual_a_sklearn(datos, k):
    Xtr, ytr, Xte, _ = datos
    propio = KNN(k=k).fit(Xtr, ytr).predict(Xte)
    ref = KNeighborsClassifier(n_neighbors=k, algorithm="brute").fit(Xtr, ytr).predict(Xte)
    assert (propio == ref).mean() >= 0.98        # solo pueden diferir en empates


def test_knn_manhattan_y_pesos(datos):
    Xtr, ytr, Xte, _ = datos
    for metrica, p in [("manhattan", 1), ("euclidiana", 2)]:
        propio = KNN(k=7, metrica=metrica, pesos="distancia").fit(Xtr, ytr).predict(Xte)
        ref = KNeighborsClassifier(7, weights="distance", p=p, algorithm="brute").fit(Xtr, ytr).predict(Xte)
        assert (propio == ref).all()


def test_knn_desempate_por_el_mas_cercano():
    X = np.array([[0.0], [1.0], [3.0], [4.0]])
    y = np.array([0, 1, 1, 0])
    # punto 0.9: vecinos k=2 -> 1.0 (clase 1) y 0.0 (clase 0): empate -> gana el más cercano (clase 1)
    assert KNN(k=2).fit(X, y).predict([[0.9]])[0] == 1


def test_k_mayor_que_n():
    X, y = np.array([[0.0], [1.0], [2.0]]), np.array([0, 0, 1])
    assert KNN(k=10).fit(X, y).predict([[5.0]])[0] == 0


def test_sintetico_forma():
    X, y, info = sintetico()
    assert X.shape == (600, 4) and set(y) == {0, 1, 2}
    assert info["etiquetas_volteadas"] == 30 and info["outliers"] == 12
