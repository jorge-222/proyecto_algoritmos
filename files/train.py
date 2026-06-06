"""
Script principal del primer entregable.

Hace dos cosas, en orden:
  1) Valida el backprop con el chequeo numerico de gradiente.
  2) Entrena el MLP sobre los digitos 8x8 usando mini-batches y reporta la
     exactitud en test (meta del documento: > 85%).

Ejecutar:
    python train.py

Parametros (n_hidden, lr, epochs, batch_size) estan expuestos en entrenar()
para los futuros experimentos de escalado con B, h y E (Fase 1).
"""

import time

import numpy as np

from mlp import MLP
from data import cargar_datos, one_hot
from gradient_check import chequeo_gradiente


def iterar_batches(X, Y, batch_size, rng):
    """Genera mini-batches barajados (uno por iteracion)."""
    n = len(X)
    idx = rng.permutation(n)
    for ini in range(0, n, batch_size):
        sel = idx[ini:ini + batch_size]
        yield X[sel], Y[sel]


def exactitud(red, X, y):
    return float(np.mean(red.predict(X) == y))


def entrenar(n_hidden=64, lr=0.1, epochs=100, batch_size=32, seed=42, verbose=True):
    X_train, y_train, X_test, y_test, _, _ = cargar_datos(seed=seed)
    Y_train = one_hot(y_train, 10)

    red = MLP(n_input=X_train.shape[1], n_hidden=n_hidden, n_output=10, seed=seed)
    rng = np.random.default_rng(seed)

    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        for Xb, Yb in iterar_batches(X_train, Y_train, batch_size, rng):
            red.forward(Xb)
            grads = red.backward(Yb)
            red.sgd_step(grads, lr)

        if verbose and (ep == 1 or ep % 10 == 0):
            l = red.loss(X_train, Y_train)
            acc = exactitud(red, X_test, y_test)
            print(f"Epoca {ep:4d} | perdida train {l:.4f} | exactitud test {acc:.4f}")

    tiempo = time.perf_counter() - t0
    return red, exactitud(red, X_test, y_test), tiempo


if __name__ == "__main__":
    print("=" * 55)
    print(" 1) CHEQUEO NUMERICO DE GRADIENTE")
    print("=" * 55)
    max_err, p99 = chequeo_gradiente()
    print(f"Error relativo maximo : {max_err:.2e}")
    print(f"Error relativo p99    : {p99:.2e}")
    print("--> OK: el backprop es correcto" if p99 < 1e-6
          else "--> ADVERTENCIA: revisar backprop")

    print()
    print("=" * 55)
    print(" 2) ENTRENAMIENTO SOBRE DIGITOS 8x8")
    print("=" * 55)
    red, acc, tiempo = entrenar()
    print("-" * 55)
    print(f"Exactitud final en test : {acc:.4f}  ({acc * 100:.1f} %)")
    print(f"Tiempo de entrenamiento : {tiempo:.2f} s")
    print(f"Meta > 85%              : {'ALCANZADA' if acc > 0.85 else 'NO alcanzada'}")
