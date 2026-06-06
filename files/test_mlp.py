"""
Pruebas unitarias minimas (base para el requisito transversal del documento).

Ejecutar:
    python test_mlp.py            # corre todas las pruebas
o con pytest si lo tienes instalado:
    pytest test_mlp.py
"""

import numpy as np

from mlp import MLP, softmax, relu, relu_grad
from data import cargar_datos, one_hot
from gradient_check import chequeo_gradiente
from train import entrenar


def test_softmax_suma_uno():
    z = np.random.default_rng(0).standard_normal((4, 5))
    s = softmax(z)
    assert np.allclose(s.sum(axis=1), 1.0), "softmax debe sumar 1 por fila"


def test_relu_y_derivada():
    z = np.array([-2.0, 0.0, 3.0])
    assert np.array_equal(relu(z), np.array([0.0, 0.0, 3.0]))
    assert np.array_equal(relu_grad(z), np.array([0.0, 0.0, 1.0]))


def test_formas_forward_backward():
    red = MLP(n_input=6, n_hidden=4, n_output=3, seed=1)
    X = np.random.default_rng(0).standard_normal((10, 6))
    Y = one_hot(np.array([0, 1, 2] * 3 + [0]), 3)
    out = red.forward(X)
    assert out.shape == (10, 3), "salida con forma incorrecta"
    grads = red.backward(Y)
    assert grads["W1"].shape == red.W1.shape
    assert grads["W2"].shape == red.W2.shape


def test_gradiente_correcto():
    _, p99 = chequeo_gradiente()
    assert p99 < 1e-6, "el backprop no coincide con el gradiente numerico"


def test_one_hot():
    Y = one_hot(np.array([0, 2, 9]), 10)
    assert Y.shape == (3, 10)
    assert Y[0, 0] == 1 and Y[1, 2] == 1 and Y[2, 9] == 1
    assert Y.sum() == 3


def test_entrenamiento_aprende():
    # entrenamiento corto: debe superar claramente el azar (0.1) y el 85%
    _, acc, _ = entrenar(epochs=30, verbose=False)
    assert acc > 0.85, f"exactitud insuficiente: {acc:.3f}"


if __name__ == "__main__":
    pruebas = [
        test_softmax_suma_uno,
        test_relu_y_derivada,
        test_formas_forward_backward,
        test_gradiente_correcto,
        test_one_hot,
        test_entrenamiento_aprende,
    ]
    fallos = 0
    for p in pruebas:
        try:
            p()
            print(f"[OK]   {p.__name__}")
        except AssertionError as e:
            fallos += 1
            print(f"[FALLO] {p.__name__}: {e}")
    print("-" * 40)
    print("Todas las pruebas pasaron." if fallos == 0 else f"{fallos} prueba(s) fallaron.")
