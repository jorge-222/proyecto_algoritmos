"""
HashPerdidas: diccionario {indice_muestra: ultima_perdida} actualizado
de forma incremental durante el forward de cada mini-batch.

Permite al hard mining consultar las perdidas en O(1) sin hacer un
forward extra sobre TODO el conjunto de entrenamiento al final de
cada epoca (el que hacia _perdida_por_muestra en train_hardmining.py).
"""

import time

import numpy as np

from mlp import MLP
from data import cargar_datos, one_hot
from train import exactitud
from seleccion import top_k_indices_heap


class HashPerdidas:
    """
    Tabla hash {indice_muestra (int): ultima_perdida (float)}.

    Se actualiza con actualizar(indices, losses) despues de cada forward,
    y se consulta con perdidas_array() para obtener el vector completo.
    """

    def __init__(self, n):
        self._datos = {}
        self._n = n

    def actualizar(self, indices, losses):
        """Registra la perdida de un batch. indices y losses son arrays 1D."""
        for idx, loss in zip(indices, losses):
            self._datos[int(idx)] = float(loss)

    def perdidas_array(self):
        """Devuelve array de perdidas de longitud n (0.0 para muestras no vistas)."""
        arr = np.zeros(self._n)
        for idx, loss in self._datos.items():
            arr[idx] = loss
        return arr

    def __getitem__(self, idx):
        return self._datos.get(int(idx), 0.0)

    def __len__(self):
        return len(self._datos)


# --------------------------------------------------------------------------- #
# Funciones de comparacion para el experimento
# --------------------------------------------------------------------------- #

def medir_tiempos_hash_vs_recomp(n_hidden=64, lr=0.1, epochs=40,
                                  batch_size=32, top_pct=0.20, seed=42):
    """
    Compara dos estrategias para obtener perdidas por muestra en hard mining:
      - hash:   captura probs del forward de cada batch (sin forward extra)
      - recomp: un forward completo sobre X_train al final de cada epoca

    Devuelve (tiempos_hash, tiempos_recomp) — listas de segundos por epoca.
    """
    eps = 1e-12
    X_train, y_train, _, _, _, _ = cargar_datos(seed=seed)
    Y_train = one_hot(y_train, 10)
    n = len(X_train)
    k_hard = max(1, int(n * top_pct))

    # ------------------------------------------------------------------ #
    # Metodo 1: Hash — los probs del forward YA calculado en el batch
    # ------------------------------------------------------------------ #
    red_h = MLP(X_train.shape[1], n_hidden, 10, seed=seed)
    rng_h = np.random.default_rng(seed)
    hash_p = HashPerdidas(n)
    tiempos_hash = []

    for _ in range(epochs):
        perm = rng_h.permutation(n)
        t0 = time.perf_counter()
        for ini in range(0, n, batch_size):
            sel = perm[ini:ini + batch_size]
            Xb, Yb = X_train[sel], Y_train[sel]
            probs = red_h.forward(Xb)           # forward normal
            red_h.sgd_step(red_h.backward(Yb), lr)
            # captura de perdidas: reutiliza probs ya calculados
            batch_losses = -np.sum(Yb * np.log(probs + eps), axis=1)
            hash_p.actualizar(sel, batch_losses)
        # consulta O(n) al hash, sin forward extra
        losses_arr = hash_p.perdidas_array()
        _ = top_k_indices_heap(losses_arr, k_hard)
        tiempos_hash.append(time.perf_counter() - t0)

    # ------------------------------------------------------------------ #
    # Metodo 2: Recomputing — forward completo al final de cada epoca
    # ------------------------------------------------------------------ #
    red_r = MLP(X_train.shape[1], n_hidden, 10, seed=seed)
    rng_r = np.random.default_rng(seed)
    tiempos_recomp = []

    for _ in range(epochs):
        perm = rng_r.permutation(n)
        t0 = time.perf_counter()
        for ini in range(0, n, batch_size):
            sel = perm[ini:ini + batch_size]
            red_r.forward(X_train[sel])
            red_r.sgd_step(red_r.backward(Y_train[sel]), lr)
        # forward extra sobre TODO X_train para obtener perdidas
        probs_all = red_r.forward(X_train)
        losses_all = -np.sum(Y_train * np.log(probs_all + eps), axis=1)
        _ = top_k_indices_heap(losses_all, k_hard)
        tiempos_recomp.append(time.perf_counter() - t0)

    return tiempos_hash, tiempos_recomp
