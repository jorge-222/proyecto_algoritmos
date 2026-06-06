"""
Carga y preparacion del dataset MNIST reducido: digitos 8x8 de scikit-learn.

  - load_digits() trae 1797 imagenes de 8x8 (= 64 features) con 10 clases (0..9).
  - Viene incluido con scikit-learn: NO requiere conexion a internet.

Aqui solo se usa scikit-learn como FUENTE de datos. El nucleo de la red
(mlp.py) sigue siendo 100% NumPy, como exige el documento.
"""

import numpy as np
from sklearn.datasets import load_digits


def cargar_datos(test_frac=0.2, seed=42):
    """
    Devuelve X_train, y_train, X_test, y_test ademas de la media y desviacion
    usadas para estandarizar (utiles si luego quieres normalizar datos nuevos).
    """
    digits = load_digits()
    X = digits.data.astype(np.float64)   # (1797, 64), valores 0..16
    y = digits.target.astype(int)        # (1797,), clases 0..9

    # Barajar antes de partir
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]

    # Particion train / test
    n_test = int(len(X) * test_frac)
    X_test, y_test = X[:n_test], y[:n_test]
    X_train, y_train = X[n_test:], y[n_test:]

    # Estandarizar con estadisticas SOLO de train (evita fuga de informacion)
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0) + 1e-8     # +eps por pixeles siempre en 0
    X_train = (X_train - mean) / std
    X_test = (X_test - mean) / std

    return X_train, y_train, X_test, y_test, mean, std


def one_hot(y, n_clases=10):
    """Convierte un vector de etiquetas en una matriz one-hot (len(y), n_clases)."""
    Y = np.zeros((len(y), n_clases))
    Y[np.arange(len(y)), y] = 1.0
    return Y
