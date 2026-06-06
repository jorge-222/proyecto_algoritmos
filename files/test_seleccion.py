"""
Pruebas unitarias para seleccion.py.

Ejecutar:
    python test_seleccion.py
o con pytest:
    pytest test_seleccion.py
"""

import numpy as np
from seleccion import (quickselect, mediana_quickselect,
                       top_k_indices_heap, top_k_indices_sort)


RNG = np.random.default_rng(0)


def test_quickselect_coincide_con_sort():
    for _ in range(20):
        n = RNG.integers(5, 200)
        arr = RNG.standard_normal(n)
        sorted_arr = np.sort(arr)
        for k in [0, n // 4, n // 2, n - 1]:
            resultado = quickselect(arr, k)
            esperado = sorted_arr[k]
            assert abs(resultado - esperado) < 1e-12, (
                f"quickselect({k}) = {resultado}, esperado {esperado}")


def test_quickselect_no_modifica_original():
    arr = np.array([3.0, 1.0, 4.0, 1.0, 5.0])
    copia = arr.copy()
    quickselect(arr, 2)
    assert np.array_equal(arr, copia), "quickselect no debe modificar el array original"


def test_quickselect_un_elemento():
    assert quickselect([42.0], 0) == 42.0


def test_mediana_coincide_con_numpy_impar():
    for _ in range(20):
        n = RNG.integers(1, 50) * 2 + 1   # n impar
        arr = RNG.standard_normal(n)
        resultado = mediana_quickselect(arr)
        esperado = float(np.median(arr))
        assert abs(resultado - esperado) < 1e-12, (
            f"mediana n={n}: got {resultado}, esperado {esperado}")


def test_mediana_coincide_con_numpy_par():
    for _ in range(20):
        n = RNG.integers(1, 50) * 2       # n par
        arr = RNG.standard_normal(n)
        resultado = mediana_quickselect(arr)
        esperado = float(np.median(arr))
        assert abs(resultado - esperado) < 1e-12, (
            f"mediana n={n}: got {resultado}, esperado {esperado}")


def test_top_k_heap_vs_sort_mismo_conjunto():
    for _ in range(20):
        n = RNG.integers(20, 300)
        k = int(RNG.integers(1, n // 2))
        losses = RNG.uniform(0.0, 5.0, size=n)
        idx_heap = set(top_k_indices_heap(losses, k))
        idx_sort = set(top_k_indices_sort(losses, k))
        assert idx_heap == idx_sort, (
            f"n={n}, k={k}: heap={idx_heap} != sort={idx_sort}")


def test_top_k_devuelve_k_indices():
    losses = np.array([0.5, 0.8, 0.3, 0.9, 0.1, 0.7])
    k = 3
    assert len(top_k_indices_heap(losses, k)) == k
    assert len(top_k_indices_sort(losses, k)) == k


def test_top_k_contiene_mayores():
    losses = np.array([0.1, 0.9, 0.3, 0.8, 0.5])
    k = 2
    esperados = {1, 3}   # indices de 0.9 y 0.8
    assert set(top_k_indices_heap(losses, k)) == esperados
    assert set(top_k_indices_sort(losses, k)) == esperados


if __name__ == "__main__":
    pruebas = [
        test_quickselect_coincide_con_sort,
        test_quickselect_no_modifica_original,
        test_quickselect_un_elemento,
        test_mediana_coincide_con_numpy_impar,
        test_mediana_coincide_con_numpy_par,
        test_top_k_heap_vs_sort_mismo_conjunto,
        test_top_k_devuelve_k_indices,
        test_top_k_contiene_mayores,
    ]
    fallos = 0
    for p in pruebas:
        try:
            p()
            print(f"[OK]   {p.__name__}")
        except AssertionError as e:
            fallos += 1
            print(f"[FALLO] {p.__name__}: {e}")
    print("-" * 50)
    print("Todas las pruebas pasaron." if fallos == 0
          else f"{fallos} prueba(s) fallaron.")
