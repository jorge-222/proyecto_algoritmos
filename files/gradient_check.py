"""
Chequeo numerico de gradiente.

Compara el gradiente analitico (el que calcula backward()) contra una
aproximacion numerica por diferencias finitas centradas:

        df/dx  ~=  ( f(x + eps) - f(x - eps) ) / (2 * eps)

Si el backprop esta bien implementado, el error relativo entre ambos debe
ser muy pequeno (tipicamente < 1e-6). Se usa un problema pequeno y aleatorio
para que el chequeo sea rapido y exhaustivo (recorre TODOS los parametros).

Nota: ReLU no es diferenciable exactamente en 0. En esos puntos-frontera el
error relativo puede dispararse de forma aislada; por eso se reporta tambien
el percentil 99, que ignora esos casos raros.
"""

import numpy as np

from mlp import MLP
from data import one_hot


def chequeo_gradiente(eps=1e-5, seed=0):
    rng = np.random.default_rng(seed)

    # Problema pequeno solo para validar la matematica
    B, n_in, n_h, n_out = 5, 8, 6, 4
    X = rng.standard_normal((B, n_in))
    y = rng.integers(0, n_out, size=B)
    Y = one_hot(y, n_out)

    red = MLP(n_in, n_h, n_out, seed=1)

    # Gradiente analitico (una sola vez, con los parametros originales)
    red.forward(X)
    grads = red.backward(Y)

    errores = []
    for nombre in ["W1", "b1", "W2", "b2"]:
        param = getattr(red, nombre)
        analitico = grads[nombre]
        it = np.nditer(param, flags=["multi_index"])
        while not it.finished:
            i = it.multi_index
            orig = param[i]

            param[i] = orig + eps
            l_mas = red.loss(X, Y)
            param[i] = orig - eps
            l_menos = red.loss(X, Y)
            param[i] = orig  # restaurar

            num = (l_mas - l_menos) / (2 * eps)
            ana = analitico[i]
            denom = max(1e-12, abs(num) + abs(ana))
            errores.append(abs(num - ana) / denom)
            it.iternext()

    errores = np.array(errores)
    return errores.max(), np.percentile(errores, 99)


if __name__ == "__main__":
    max_err, p99 = chequeo_gradiente()
    print(f"Error relativo maximo : {max_err:.2e}")
    print(f"Error relativo p99    : {p99:.2e}")
    print("OK: backprop correcto" if p99 < 1e-6 else "ADVERTENCIA: revisar backprop")
