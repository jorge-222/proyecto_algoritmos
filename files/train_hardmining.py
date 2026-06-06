"""
Entrenamiento con hard mining para la Fase 2 (RA2).

Hard mining: al final de cada epoca se calcula la perdida por muestra,
se seleccionan con top_k_indices_heap el top-k% de mayor perdida, y en
la siguiente epoca esas muestras se duplican (oversampling).

Exporta:
  entrenar_por_epocas(...)      → entrenamiento uniforme, devuelve accs por epoca
  entrenar_hardmining(...)      → con hard mining, devuelve accs por epoca
"""

import numpy as np

from mlp import MLP, cross_entropy
from data import cargar_datos, one_hot
from train import iterar_batches, exactitud
from seleccion import top_k_indices_heap


def _perdida_por_muestra(red, X, Y_onehot):
    """Cross-entropy por muestra (sin promediar). Forma de salida: (n,)."""
    probs = red.forward(X)
    eps = 1e-12
    return -np.sum(Y_onehot * np.log(probs + eps), axis=1)


def entrenar_por_epocas(n_hidden=64, lr=0.1, epochs=60,
                        batch_size=32, seed=42):
    """
    Entrenamiento uniforme estandar.
    Devuelve lista de exactitud en test al final de cada epoca.
    """
    X_train, y_train, X_test, y_test, _, _ = cargar_datos(seed=seed)
    Y_train = one_hot(y_train, 10)

    red = MLP(n_input=X_train.shape[1], n_hidden=n_hidden,
              n_output=10, seed=seed)
    rng = np.random.default_rng(seed)
    accs = []

    for _ in range(epochs):
        for Xb, Yb in iterar_batches(X_train, Y_train, batch_size, rng):
            red.forward(Xb)
            red.sgd_step(red.backward(Yb), lr)
        accs.append(exactitud(red, X_test, y_test))

    return accs


def entrenar_hardmining(n_hidden=64, lr=0.1, epochs=60,
                        batch_size=32, top_pct=0.20, seed=42):
    """
    Entrenamiento con hard mining (oversampling del top_pct% mas dificil).
    Devuelve lista de exactitud en test al final de cada epoca.
    """
    X_train, y_train, X_test, y_test, _, _ = cargar_datos(seed=seed)
    Y_train = one_hot(y_train, 10)
    n = len(X_train)
    k_hard = max(1, int(n * top_pct))

    red = MLP(n_input=X_train.shape[1], n_hidden=n_hidden,
              n_output=10, seed=seed)
    rng = np.random.default_rng(seed)
    accs = []

    # Primera epoca: entrenamiento normal (sin hard indices previos)
    hard_idx = np.array([], dtype=int)

    for ep in range(epochs):
        if ep == 0 or len(hard_idx) == 0:
            X_ep, Y_ep = X_train, Y_train
        else:
            # Sobremuestrear las muestras mas dificiles
            X_ep = np.concatenate([X_train, X_train[hard_idx]])
            Y_ep = np.concatenate([Y_train, Y_train[hard_idx]])

        for Xb, Yb in iterar_batches(X_ep, Y_ep, batch_size, rng):
            red.forward(Xb)
            red.sgd_step(red.backward(Yb), lr)

        # Calcular perdida por muestra y seleccionar los mas dificiles
        losses = _perdida_por_muestra(red, X_train, Y_train)
        hard_idx = np.array(top_k_indices_heap(losses, k_hard))

        accs.append(exactitud(red, X_test, y_test))

    return accs
