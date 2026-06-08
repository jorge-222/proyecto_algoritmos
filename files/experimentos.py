"""
Experimentos de escalado para la Fase 1 (RA1).

Mide tiempo de entrenamiento y exactitud variando un parametro a la vez:
  - h  en {8,16,32,64,128,256,512}  con B=32, E=30
  - B  en {4,8,16,32,64,128,256}    con h=64, E=30
  - E  en {10,20,40,60,80,100}      con h=64, B=32
  - memoria (n de parametros)       para los mismos h de arriba

Salidas:
  ../figuras/tiempo_vs_h.png
  ../figuras/tiempo_vs_B.png
  ../figuras/tiempo_vs_E.png
  ../figuras/memoria_vs_h.png
  ../resultados.csv
"""

import time
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mlp import MLP
from data import cargar_datos, one_hot
from train import iterar_batches, exactitud

# ------------------------------------------------------------------ #
# Directorios de salida
# ------------------------------------------------------------------ #
BASE = os.path.dirname(os.path.abspath(__file__))
DIR_FIG = os.path.join(BASE, "..", "figuras")
CSV_PATH = os.path.join(BASE, "..", "resultados.csv")
os.makedirs(DIR_FIG, exist_ok=True)

# ------------------------------------------------------------------ #
# Datos (se cargan una sola vez)
# ------------------------------------------------------------------ #
X_train, y_train, X_test, y_test, _, _ = cargar_datos(seed=42)
Y_train = one_hot(y_train, 10)
n_train = len(X_train)
d = X_train.shape[1]   # 64
k = 10

print(f"Dataset: n_train={n_train}, d={d}, k={k}\n")


def entrenar_y_medir(n_hidden, lr, epochs, batch_size, seed=42):
    """Entrena un MLP y devuelve (tiempo_s, exactitud_test)."""
    red = MLP(n_input=d, n_hidden=n_hidden, n_output=k, seed=seed)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    for _ in range(epochs):
        for Xb, Yb in iterar_batches(X_train, Y_train, batch_size, rng):
            red.forward(Xb)
            red.sgd_step(red.backward(Yb), lr)
    tiempo = time.perf_counter() - t0
    acc = exactitud(red, X_test, y_test)
    return tiempo, acc


def n_params(h):
    return d * h + h + h * k + k


# ------------------------------------------------------------------ #
# Filas para el CSV
# ------------------------------------------------------------------ #
filas = []   # (experimento, param_nombre, param_valor, tiempo_s, exactitud)

# ================================================================== #
# Experimento 1: variar h  (B=32, E=200)
# ================================================================== #
hs = [2, 3, 4, 5, 6, 8, 16, 32, 64, 128, 256, 512]
B_fijo, E_fijo, lr = 32, 200, 0.1

print("=== Experimento 1: variar h ===")
tiempos_h, accs_h = [], []
for h in hs:
    t, acc = entrenar_y_medir(h, lr, E_fijo, B_fijo)
    tiempos_h.append(t)
    accs_h.append(acc)
    filas.append(("h", h, t, acc))
    print(f"  h={h:4d} | tiempo={t:.3f}s | acc={acc:.4f}")

# ================================================================== #
# Experimento 2: variar B  (h=64, E=30)
# ================================================================== #
Bs = [4, 8, 16, 32, 64, 128, 256]
h_fijo = 4

print("\n=== Experimento 2: variar B ===")
tiempos_B, accs_B = [], []
for B in Bs:
    t, acc = entrenar_y_medir(h_fijo, lr, E_fijo, B)
    tiempos_B.append(t)
    accs_B.append(acc)
    filas.append(("B", B, t, acc))
    print(f"  B={B:4d} | tiempo={t:.3f}s | acc={acc:.4f}")

# ================================================================== #
# Experimento 3: variar E  (h=64, B=32)
# ================================================================== #
Es = [10, 20, 40, 80, 120, 160, 200]

print("\n=== Experimento 3: variar E ===")
tiempos_E, accs_E = [], []
for E in Es:
    t, acc = entrenar_y_medir(h_fijo, lr, E, B_fijo)
    tiempos_E.append(t)
    accs_E.append(acc)
    filas.append(("E", E, t, acc))
    print(f"  E={E:4d} | tiempo={t:.3f}s | acc={acc:.4f}")

# ================================================================== #
# Experimento 4: memoria vs h
# ================================================================== #
params_h = [n_params(h) for h in hs]

# ================================================================== #
# Guardar CSV
# ================================================================== #
with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["experimento", "param_valor", "tiempo_s", "exactitud"])
    for exp, val, t, acc in filas:
        w.writerow([exp, val, f"{t:.6f}", f"{acc:.6f}"])
print(f"\nCSV guardado en {CSV_PATH}")

# ================================================================== #
# Figuras
# ================================================================== #

def guardar(nombre):
    ruta = os.path.join(DIR_FIG, nombre)
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()
    print(f"Figura guardada: {ruta}")


# --- 1. tiempo_vs_h (con ajuste lineal) ---
fig, ax = plt.subplots()
ax.plot(hs, tiempos_h, "o-", color="steelblue", label="medido")
coef = np.polyfit(hs, tiempos_h, 1)
x_fit = np.linspace(min(hs), max(hs), 200)
ax.plot(x_fit, np.polyval(coef, x_fit), "--", color="tomato",
        label=f"ajuste lineal (pendiente={coef[0]*1000:.3f} ms/unidad-h)")
# Marcar h=4 como modelo elegido
idx4 = hs.index(4)
ax.axvline(4, color="limegreen", linestyle=":", linewidth=1.5,
           label="h=4 (modelo del protocolo)")
ax2 = ax.twinx()
ax2.plot(hs, accs_h, "s--", color="darkorange", alpha=0.8, label="exactitud test")
ax2.axhline(0.85, color="crimson", linestyle="-.", linewidth=1.2,
            label="Meta 85 %")
ax2.set_ylabel("Exactitud en test", color="darkorange")
ax2.tick_params(axis="y", labelcolor="darkorange")
ax.set_xlabel("Neuronas ocultas h")
ax.set_ylabel("Tiempo de entrenamiento (s)")
ax.set_title("Tiempo y exactitud vs h  (B=32, E=200)")
lines1, labels1 = ax.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=7)
guardar("tiempo_vs_h.png")

# --- 2. tiempo_vs_B ---
fig, ax1 = plt.subplots()
color1, color2 = "steelblue", "darkorange"
ax1.plot(Bs, tiempos_B, "o-", color=color1, label="tiempo")
ax1.set_xlabel("Tamaño de batch B")
ax1.set_ylabel("Tiempo de entrenamiento (s)", color=color1)
ax1.tick_params(axis="y", labelcolor=color1)
ax2 = ax1.twinx()
ax2.plot(Bs, accs_B, "s--", color=color2, label="exactitud")
ax2.set_ylabel("Exactitud en test", color=color2)
ax2.tick_params(axis="y", labelcolor=color2)
ax1.set_title("Tiempo y exactitud vs B  (h=4, E=200)")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right")
guardar("tiempo_vs_B.png")

# --- 3. tiempo_vs_E con exactitud ---
fig, ax1 = plt.subplots()
ax1.plot(Es, tiempos_E, "o-", color="steelblue", label="tiempo")
ax1.set_xlabel("Épocas E")
ax1.set_ylabel("Tiempo de entrenamiento (s)", color="steelblue")
ax1.tick_params(axis="y", labelcolor="steelblue")
ax2 = ax1.twinx()
ax2.plot(Es, accs_E, "s--", color="darkorange", label="exactitud test")
ax2.axhline(0.85, color="crimson", linestyle="-.", linewidth=1.2,
            label="Meta 85 %")
ax2.set_ylabel("Exactitud en test", color="darkorange")
ax2.tick_params(axis="y", labelcolor="darkorange")
ax1.set_title("Tiempo y exactitud vs E  (h=4, B=32)")
lines1, labels1 = ax1.get_legend_handles_labels()
lines2, labels2 = ax2.get_legend_handles_labels()
ax1.legend(lines1 + lines2, labels1 + labels2, loc="center right", fontsize=8)
guardar("tiempo_vs_E.png")

# --- 4. memoria_vs_h ---
fig, ax = plt.subplots()
ax.plot(hs, params_h, "o-", color="mediumseagreen")
ax.set_xlabel("Neuronas ocultas h")
ax.set_ylabel("Número de parámetros")
ax.set_title("Parámetros del modelo vs h")
guardar("memoria_vs_h.png")

print("\nListo.")
