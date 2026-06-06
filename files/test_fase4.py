"""
Pruebas unitarias para la Fase 4 (RA4).

Cubre: Heapsort, Quicksort y k-NN.

Ejecutar:
    python test_fase4.py
o con pytest:
    pytest test_fase4.py
"""

import numpy as np

from ordenamiento import heapsort, quicksort
from knn import KNN
from data import cargar_datos

RNG = np.random.default_rng(7)


# ====================================================================== #
# Tests de Heapsort
# ====================================================================== #

def test_heapsort_coincide_con_npsort():
    for _ in range(20):
        n = int(RNG.integers(1, 300))
        arr = RNG.standard_normal(n)
        resultado = heapsort(arr)
        esperado  = list(np.sort(arr))
        assert len(resultado) == len(esperado)
        for r, e in zip(resultado, esperado):
            assert abs(r - e) < 1e-12, f"heapsort diferencia {r} vs {e}"


def test_heapsort_caso_ya_ordenado():
    arr = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert heapsort(arr) == sorted(arr)


def test_heapsort_caso_inverso():
    arr = [5.0, 4.0, 3.0, 2.0, 1.0]
    assert heapsort(arr) == [1.0, 2.0, 3.0, 4.0, 5.0]


def test_heapsort_un_elemento():
    assert heapsort([42.0]) == [42.0]


def test_heapsort_no_modifica_original():
    arr = [3.0, 1.0, 2.0]
    copia = arr[:]
    heapsort(arr)
    assert arr == copia, "heapsort no debe modificar el array original"


# ====================================================================== #
# Tests de Quicksort
# ====================================================================== #

def test_quicksort_coincide_con_npsort():
    for _ in range(20):
        n = int(RNG.integers(1, 300))
        arr = RNG.standard_normal(n)
        resultado = quicksort(arr)
        esperado  = list(np.sort(arr))
        for r, e in zip(resultado, esperado):
            assert abs(r - e) < 1e-12, f"quicksort diferencia {r} vs {e}"


def test_quicksort_caso_duplicados():
    arr = [3.0, 1.0, 3.0, 2.0, 1.0]
    assert quicksort(arr) == [1.0, 1.0, 2.0, 3.0, 3.0]


def test_quicksort_un_elemento():
    assert quicksort([7.0]) == [7.0]


def test_quicksort_no_modifica_original():
    arr = [9.0, 3.0, 6.0]
    copia = arr[:]
    quicksort(arr)
    assert arr == copia, "quicksort no debe modificar el array original"


def test_heapsort_quicksort_iguales():
    for _ in range(10):
        n = int(RNG.integers(2, 200))
        arr = RNG.standard_normal(n)
        assert heapsort(arr) == quicksort(arr), \
            "heapsort y quicksort deben devolver el mismo resultado"


# ====================================================================== #
# Tests de k-NN
# ====================================================================== #

def _datos():
    return cargar_datos(seed=42)


def test_knn_supera_azar():
    X_train, y_train, X_test, y_test, _, _ = _datos()
    clf = KNN(k=1)
    clf.fit(X_train, y_train)
    acc = clf.score(X_test, y_test)
    assert acc > 0.10, f"k-NN debe superar el azar (10%), obtuvo {acc:.4f}"


def test_knn_k1_alta_exactitud():
    X_train, y_train, X_test, y_test, _, _ = _datos()
    clf = KNN(k=1)
    clf.fit(X_train, y_train)
    acc = clf.score(X_test, y_test)
    assert acc > 0.85, f"k-NN k=1 debe superar 85%, obtuvo {acc:.4f}"


def test_knn_predict_forma():
    X_train, y_train, X_test, y_test, _, _ = _datos()
    clf = KNN(k=3)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    assert preds.shape == (len(X_test),), "predict debe devolver (n_test,)"


def test_knn_clases_validas():
    X_train, y_train, X_test, y_test, _, _ = _datos()
    clf = KNN(k=5)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)
    assert set(preds).issubset(set(range(10))), "predicciones deben ser clases 0-9"


def test_knn_memoria_bytes():
    X_train, y_train, X_test, y_test, _, _ = _datos()
    clf = KNN(k=1)
    clf.fit(X_train, y_train)
    mem = clf.memoria_bytes()
    assert mem > 0, "memoria debe ser positiva tras fit"


if __name__ == "__main__":
    pruebas = [
        test_heapsort_coincide_con_npsort,
        test_heapsort_caso_ya_ordenado,
        test_heapsort_caso_inverso,
        test_heapsort_un_elemento,
        test_heapsort_no_modifica_original,
        test_quicksort_coincide_con_npsort,
        test_quicksort_caso_duplicados,
        test_quicksort_un_elemento,
        test_quicksort_no_modifica_original,
        test_heapsort_quicksort_iguales,
        test_knn_supera_azar,
        test_knn_k1_alta_exactitud,
        test_knn_predict_forma,
        test_knn_clases_validas,
        test_knn_memoria_bytes,
    ]
    fallos = 0
    for p in pruebas:
        try:
            p()
            print(f"[OK]   {p.__name__}")
        except AssertionError as e:
            fallos += 1
            print(f"[FALLO] {p.__name__}: {e}")
    print("-" * 55)
    print("Todas las pruebas pasaron." if fallos == 0
          else f"{fallos} prueba(s) fallaron.")
