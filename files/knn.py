"""
Clasificador k-NN desde cero para la Fase 4 (RA4).

Diseño:
  - Distancias euclídeas vectorizadas con NumPy (broadcasting).
  - Seleccion de los k vecinos mas cercanos reutilizando top_k_indices_heap
    de seleccion.py: se pasan las distancias negadas (-d) de modo que los k
    mayores valores negados equivalen a los k menores valores de distancia.
  - Voto por mayoria con np.bincount.

k-NN es un aprendiz perezoso: no tiene fase de entrenamiento, pero almacena
todo el conjunto de entrenamiento (mucho mas memoria que el MLP).
"""

import time

import numpy as np

from seleccion import top_k_indices_heap


class KNN:
    def __init__(self, k=1):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X_train, y_train):
        """'Entrenamiento' trivial: solo almacena los datos."""
        self.X_train = X_train
        self.y_train = y_train

    def _distancias(self, X_test):
        """
        Distancias euclídeas vectorizadas. Usa la identidad:
          ||a - b||^2 = ||a||^2 + ||b||^2 - 2·(a·b^T)
        Devuelve matriz (n_test, n_train).
        """
        sq_train = np.sum(self.X_train ** 2, axis=1)   # (n_train,)
        sq_test  = np.sum(X_test ** 2, axis=1)          # (n_test,)
        dists_sq = sq_test[:, None] + sq_train[None, :] \
                   - 2.0 * (X_test @ self.X_train.T)
        return np.sqrt(np.maximum(0.0, dists_sq))       # (n_test, n_train)

    def predict(self, X_test):
        """Predice etiquetas para X_test. Complejidad: O(n_test·n_train·log k)."""
        dists = self._distancias(X_test)
        preds = []
        for i in range(len(X_test)):
            # k vecinos mas cercanos = k mayores de (-distancias)
            knn_idx = top_k_indices_heap(-dists[i], self.k)
            labels = self.y_train[knn_idx]
            preds.append(int(np.bincount(labels, minlength=10).argmax()))
        return np.array(preds)

    def score(self, X_test, y_test):
        return float(np.mean(self.predict(X_test) == y_test))

    def memoria_bytes(self):
        """Bytes ocupados por los datos de entrenamiento almacenados."""
        return (self.X_train.nbytes + self.y_train.nbytes
                if self.X_train is not None else 0)


def evaluar_knn(ks=(1, 3, 5, 7)):
    """
    Carga datos, ajusta un KNN para cada k en ks, mide exactitud y tiempo
    de prediccion. Devuelve (accs, tiempos_predict).
    """
    from data import cargar_datos
    X_train, y_train, X_test, y_test, _, _ = cargar_datos(seed=42)

    accs, tiempos = [], []
    for k in ks:
        clf = KNN(k=k)
        clf.fit(X_train, y_train)
        t0 = time.perf_counter()
        acc = clf.score(X_test, y_test)
        t = time.perf_counter() - t0
        accs.append(acc)
        tiempos.append(t)
        print(f"  k={k} | acc={acc:.4f} | predict={t:.3f} s")

    return accs, tiempos
