"""
ColaDeLotes: mini-batches como cola FIFO sobre collections.deque.

El loop de entrenamiento saca lotes de la cola en vez de usar el
generador iterar_batches. El rendimiento es equivalente (ambos son O(1)
por lote), pero la deque permite inspeccionar y reordenar la cola si
fuera necesario en fases posteriores.
"""

from collections import deque
import time

import numpy as np

from mlp import MLP
from data import cargar_datos, one_hot
from train import exactitud


class ColaDeLotes:
    """
    Cola FIFO de indices de mini-batch implementada sobre deque.

    Uso:
        cola = ColaDeLotes(n, batch_size, rng)
        cola.rellenar()          # baraja y carga la cola para una epoca
        for sel in cola:         # itera sacando lotes en orden FIFO
            Xb, Yb = X[sel], Y[sel]
    """

    def __init__(self, n, batch_size, rng):
        self._n = n
        self._batch_size = batch_size
        self._rng = rng
        self._deque = deque()

    def rellenar(self):
        """Baraja indices y carga todos los mini-batches en la cola."""
        idx = self._rng.permutation(self._n)
        self._deque.clear()
        for ini in range(0, self._n, self._batch_size):
            self._deque.append(idx[ini:ini + self._batch_size])

    def __iter__(self):
        return self

    def __next__(self):
        if not self._deque:
            raise StopIteration
        return self._deque.popleft()

    def __len__(self):
        return len(self._deque)

    def esta_vacia(self):
        return len(self._deque) == 0


# --------------------------------------------------------------------------- #
# Funciones de comparacion para el experimento
# --------------------------------------------------------------------------- #

def medir_tiempos_cola_vs_gen(n_hidden=64, lr=0.1, epochs=40,
                               batch_size=32, seed=42):
    """
    Entrena el mismo numero de epocas con ambos metodos y mide tiempo por epoca.
    Devuelve (tiempos_cola, tiempos_gen) como listas de flotantes (segundos).
    """
    from train import iterar_batches

    X_train, y_train, _, _, _, _ = cargar_datos(seed=seed)
    Y_train = one_hot(y_train, 10)
    n = len(X_train)

    # --- ColaDeLotes ---
    red_c = MLP(X_train.shape[1], n_hidden, 10, seed=seed)
    rng_c = np.random.default_rng(seed)
    cola = ColaDeLotes(n, batch_size, rng_c)
    tiempos_cola = []

    for _ in range(epochs):
        cola.rellenar()
        t0 = time.perf_counter()
        for sel in cola:
            red_c.forward(X_train[sel])
            red_c.sgd_step(red_c.backward(Y_train[sel]), lr)
        tiempos_cola.append(time.perf_counter() - t0)

    # --- Generador iterar_batches ---
    red_g = MLP(X_train.shape[1], n_hidden, 10, seed=seed)
    rng_g = np.random.default_rng(seed)
    tiempos_gen = []

    for _ in range(epochs):
        t0 = time.perf_counter()
        for Xb, Yb in iterar_batches(X_train, Y_train, batch_size, rng_g):
            red_g.forward(Xb)
            red_g.sgd_step(red_g.backward(Yb), lr)
        tiempos_gen.append(time.perf_counter() - t0)

    return tiempos_cola, tiempos_gen
