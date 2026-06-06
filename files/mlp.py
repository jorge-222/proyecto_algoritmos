"""
Nucleo de la red neuronal (MLP) implementado desde cero con NumPy.

Arquitectura:  entrada -> capa oculta (ReLU) -> capa de salida (softmax)
Perdida:       entropia cruzada (cross-entropy)

Este es el "motor" reutilizado del proyecto viejo, pero reescrito para:
  - operar VECTORIZADO sobre mini-batches (no muestra por muestra), y
  - separar forward / backward / paso de SGD en metodos claros,
    de modo que el chequeo numerico de gradiente pueda validarlos.

Sin frameworks de alto nivel: solo NumPy.
"""

import numpy as np


# --------------------------------------------------------------------------- #
# Funciones de activacion y perdida
# --------------------------------------------------------------------------- #
def relu(z):
    return np.maximum(0.0, z)


def relu_grad(z):
    # derivada de ReLU: 1 si z > 0, 0 en otro caso
    return (z > 0.0).astype(z.dtype)


def softmax(z):
    # version numericamente estable: se resta el maximo por fila
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def cross_entropy(probs, y_onehot):
    # perdida promedio sobre el batch
    B = probs.shape[0]
    eps = 1e-12  # evita log(0)
    return -np.sum(y_onehot * np.log(probs + eps)) / B


# --------------------------------------------------------------------------- #
# Red neuronal
# --------------------------------------------------------------------------- #
class MLP:
    def __init__(self, n_input, n_hidden, n_output, seed=42):
        rng = np.random.default_rng(seed)
        # Inicializacion He (apropiada para ReLU)
        self.W1 = rng.standard_normal((n_input, n_hidden)) * np.sqrt(2.0 / n_input)
        self.b1 = np.zeros(n_hidden)
        self.W2 = rng.standard_normal((n_hidden, n_output)) * np.sqrt(2.0 / n_hidden)
        self.b2 = np.zeros(n_output)
        self._cache = {}

    def forward(self, X):
        """Propagacion hacia adelante. X tiene forma (B, n_input)."""
        Z1 = X @ self.W1 + self.b1      # (B, n_hidden)
        A1 = relu(Z1)                   # (B, n_hidden)
        Z2 = A1 @ self.W2 + self.b2     # (B, n_output)
        A2 = softmax(Z2)                # (B, n_output)
        # se guarda lo necesario para el backprop
        self._cache = {"X": X, "Z1": Z1, "A1": A1, "A2": A2}
        return A2

    def backward(self, y_onehot):
        """
        Retropropagacion. Devuelve los gradientes promediados sobre el batch.
        Requiere haber llamado forward() antes.
        """
        c = self._cache
        X, Z1, A1, A2 = c["X"], c["Z1"], c["A1"], c["A2"]
        B = X.shape[0]

        # gradiente de (softmax + entropia cruzada) respecto a Z2
        dZ2 = (A2 - y_onehot) / B        # (B, n_output)
        dW2 = A1.T @ dZ2                 # (n_hidden, n_output)
        db2 = np.sum(dZ2, axis=0)        # (n_output,)

        dA1 = dZ2 @ self.W2.T            # (B, n_hidden)
        dZ1 = dA1 * relu_grad(Z1)        # (B, n_hidden)
        dW1 = X.T @ dZ1                  # (n_input, n_hidden)
        db1 = np.sum(dZ1, axis=0)        # (n_hidden,)

        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

    def sgd_step(self, grads, lr):
        """Actualizacion por descenso de gradiente estocastico."""
        self.W1 -= lr * grads["W1"]
        self.b1 -= lr * grads["b1"]
        self.W2 -= lr * grads["W2"]
        self.b2 -= lr * grads["b2"]

    def loss(self, X, y_onehot):
        """Perdida de entropia cruzada para un conjunto (usada por el chequeo)."""
        probs = self.forward(X)
        return cross_entropy(probs, y_onehot)

    def predict(self, X):
        """Clase predicha (indice de mayor probabilidad) para cada muestra."""
        return np.argmax(self.forward(X), axis=1)
