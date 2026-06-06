"""
Pruebas unitarias para la Fase 3 (RA3).

Cubre: ColaDeLotes, HashPerdidas y poda por magnitud.

Ejecutar:
    python test_fase3.py
o con pytest:
    pytest test_fase3.py
"""

import copy
import numpy as np

from cola_lotes import ColaDeLotes
from hash_perdidas import HashPerdidas
from poda import podar_por_magnitud, medir_sparsity, pesos_no_nulos
from train import entrenar

RNG = np.random.default_rng(99)


# ====================================================================== #
# Tests de ColaDeLotes
# ====================================================================== #

def test_cola_entrega_todos_una_vez():
    n, B = 100, 10
    rng = np.random.default_rng(0)
    cola = ColaDeLotes(n, B, rng)
    cola.rellenar()
    indices = []
    for sel in cola:
        indices.extend(sel.tolist())
    assert sorted(indices) == list(range(n)), \
        "ColaDeLotes debe entregar todos los indices exactamente una vez"


def test_cola_num_lotes_exacto():
    for n, B in [(100, 10), (1438, 32), (50, 7)]:
        rng = np.random.default_rng(0)
        cola = ColaDeLotes(n, B, rng)
        cola.rellenar()
        import math
        esperado = math.ceil(n / B)
        assert len(cola) == esperado, f"n={n} B={B}: esperado {esperado} lotes"


def test_cola_vacia_tras_iterar():
    rng = np.random.default_rng(0)
    cola = ColaDeLotes(20, 5, rng)
    cola.rellenar()
    for _ in cola:
        pass
    assert cola.esta_vacia(), "cola debe estar vacia tras iterar"


def test_cola_rellenar_dos_veces():
    rng = np.random.default_rng(0)
    cola = ColaDeLotes(30, 10, rng)
    cola.rellenar()
    for _ in cola:
        pass
    cola.rellenar()
    indices = []
    for sel in cola:
        indices.extend(sel.tolist())
    assert sorted(indices) == list(range(30)), \
        "rellenar dos veces debe dar todos los indices de nuevo"


# ====================================================================== #
# Tests de HashPerdidas
# ====================================================================== #

def test_hash_almacena_y_recupera():
    h = HashPerdidas(10)
    indices = np.array([0, 2, 7])
    losses = np.array([0.31, 0.72, 0.55])
    h.actualizar(indices, losses)
    arr = h.perdidas_array()
    assert abs(arr[0] - 0.31) < 1e-12
    assert abs(arr[2] - 0.72) < 1e-12
    assert abs(arr[7] - 0.55) < 1e-12
    assert arr[1] == 0.0, "indice no visto debe devolver 0"


def test_hash_sobreescribe_correctamente():
    h = HashPerdidas(5)
    h.actualizar(np.array([3]), np.array([0.9]))
    h.actualizar(np.array([3]), np.array([0.1]))  # sobrescribe
    assert abs(h[3] - 0.1) < 1e-12, "debe guardar el ultimo valor"


def test_hash_longitud():
    h = HashPerdidas(100)
    h.actualizar(np.array([0, 5, 10, 50]), np.array([0.1, 0.2, 0.3, 0.4]))
    assert len(h) == 4


def test_hash_perdidas_array_longitud():
    n = 50
    h = HashPerdidas(n)
    arr = h.perdidas_array()
    assert arr.shape == (n,), "perdidas_array debe tener longitud n"
    assert arr.sum() == 0.0, "sin actualizaciones, todo debe ser 0"


# ====================================================================== #
# Tests de poda
# ====================================================================== #

def _red_entrenada():
    red, _, _ = entrenar(n_hidden=64, epochs=20, verbose=False)
    return red


def test_poda_sparsity_aproximada():
    red = _red_entrenada()
    for p in [0.1, 0.3, 0.5, 0.7]:
        r = copy.deepcopy(red)
        sp = podar_por_magnitud(r, p)
        # Tolerancia: +/- 1 peso extra por posibles empates en magnitud
        N = r.W1.size + r.W2.size
        tol = 1.0 / N + 1e-6
        assert abs(sp - p) <= tol, \
            f"poda p={p}: sparsity={sp:.4f}, tolerancia={tol:.4f}"


def test_poda_p0_sin_cambio():
    red = _red_entrenada()
    W1_orig = red.W1.copy()
    W2_orig = red.W2.copy()
    sp = podar_por_magnitud(red, 0.0)
    assert sp == 0.0
    assert np.array_equal(red.W1, W1_orig)
    assert np.array_equal(red.W2, W2_orig)


def test_poda_p1_todo_cero():
    red = _red_entrenada()
    sp = podar_por_magnitud(red, 1.0)
    assert sp == 1.0
    assert np.all(red.W1 == 0.0)
    assert np.all(red.W2 == 0.0)


def test_poda_modelo_corre():
    red = _red_entrenada()
    podar_por_magnitud(red, 0.5)
    X_dummy = RNG.standard_normal((10, 64))
    pred = red.predict(X_dummy)
    assert pred.shape == (10,), "modelo podado debe poder predecir"


def test_poda_pesos_no_nulos():
    red = _red_entrenada()
    N = red.W1.size + red.W2.size
    p = 0.4
    podar_por_magnitud(red, p)
    nnulos = pesos_no_nulos(red)
    esperado = N - int(N * p)
    tol = 2  # al mas 2 diferencia por empates
    assert abs(nnulos - esperado) <= tol, \
        f"pesos no nulos: {nnulos}, esperado ~{esperado}"


if __name__ == "__main__":
    pruebas = [
        test_cola_entrega_todos_una_vez,
        test_cola_num_lotes_exacto,
        test_cola_vacia_tras_iterar,
        test_cola_rellenar_dos_veces,
        test_hash_almacena_y_recupera,
        test_hash_sobreescribe_correctamente,
        test_hash_longitud,
        test_hash_perdidas_array_longitud,
        test_poda_sparsity_aproximada,
        test_poda_p0_sin_cambio,
        test_poda_p1_todo_cero,
        test_poda_modelo_corre,
        test_poda_pesos_no_nulos,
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
