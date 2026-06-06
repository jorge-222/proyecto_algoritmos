"""
Poda de pesos por magnitud usando quickselect (Theta(N)).

podar_por_magnitud(red, p):
  Encuentra el umbral = el (p*N)-esimo |peso| mas pequeno con quickselect
  y pone a cero todos los pesos con |w| <= umbral.
  Complejidad: Theta(N) en promedio, vs Theta(N log N) si se ordenara todo.
  Solo poda W1 y W2 (los biases son pequenos y no se suelen podar).
"""

import copy

import numpy as np

from seleccion import quickselect


def podar_por_magnitud(red, p):
    """
    Poda la fraccion p (0..1) de pesos de menor magnitud en W1 y W2.
    Modifica la red en su lugar.
    Devuelve la sparsity real (fraccion de ceros tras la poda).

    Usa quickselect para hallar el umbral en Theta(N) promedio.
    """
    mags = np.concatenate([np.abs(red.W1.ravel()), np.abs(red.W2.ravel())])
    N = len(mags)
    k = int(N * p)

    if k == 0:
        return 0.0
    if k >= N:
        red.W1[:] = 0.0
        red.W2[:] = 0.0
        return 1.0

    # El (k-1)-esimo menor en magnitud (0-indexado) es el umbral
    umbral = quickselect(mags, k - 1)

    # Poner a cero todos los pesos con |w| <= umbral
    red.W1[np.abs(red.W1) <= umbral] = 0.0
    red.W2[np.abs(red.W2) <= umbral] = 0.0

    return medir_sparsity(red)


def medir_sparsity(red):
    """Fraccion de ceros en W1 y W2."""
    total = red.W1.size + red.W2.size
    ceros = int(np.sum(red.W1 == 0)) + int(np.sum(red.W2 == 0))
    return ceros / total


def pesos_no_nulos(red):
    """Numero de pesos distintos de cero en W1 y W2."""
    return int(np.sum(red.W1 != 0)) + int(np.sum(red.W2 != 0))


def experimento_poda(red_base, X_test, y_test, ps):
    """
    Para cada p en ps (lista de fracciones), crea una copia de red_base,
    la poda y mide sparsity, pesos no nulos y exactitud en test.

    Devuelve tres listas: (sparsities, n_no_nulos, exactitudes).
    """
    from train import exactitud

    sparsities, nnulos, accs = [], [], []
    for p in ps:
        r = copy.deepcopy(red_base)
        sp = podar_por_magnitud(r, p)
        sparsities.append(sp)
        nnulos.append(pesos_no_nulos(r))
        accs.append(exactitud(r, X_test, y_test))

    return sparsities, nnulos, accs
