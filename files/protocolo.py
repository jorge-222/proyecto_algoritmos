"""
Protocolo del profesor para el MLP de dígitos 8×8 con h=4.

Pasos:
  1. Entrenamiento base: h=4 y h=2, 200 épocas (B=32, lr=0.1) → exactitud test.
     Confirma que h=2 no supera 85 % y h=4 sí.
  2. Sobre la red h=4 entrenada:
       - Comparar hard mining vs uniforme (60 épocas)
       - Poda por magnitud: exactitud y sparsity para p en {0..0.9}
  3. 5 corridas de 10 000 épocas (semillas 0..4) con h=4:
       media ± desviación, comparado con 200 épocas.
     Confirma límite de capacidad: más épocas no ayudan.

Salidas:
  ../resultados_protocolo.csv
  ../figuras/protocolo_convergencia.png
"""

import copy
import csv
import os
import time

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mlp import MLP
from data import cargar_datos, one_hot
from train import iterar_batches, exactitud
from train_hardmining import entrenar_por_epocas, entrenar_hardmining
from poda import podar_por_magnitud, medir_sparsity

BASE    = os.path.dirname(os.path.abspath(__file__))
DIR_FIG = os.path.join(BASE, "..", "figuras")
CSV_OUT = os.path.join(BASE, "..", "resultados_protocolo.csv")
os.makedirs(DIR_FIG, exist_ok=True)

# ------------------------------------------------------------------ #
# Parámetros del protocolo
# ------------------------------------------------------------------ #
H       = 4        # modelo objetivo (mínimo que supera 85 %)
H2      = 2        # h insuficiente para demostrar límite de capacidad
LR      = 0.1
B       = 32
E_BASE  = 200
E_LARGO = 10_000
N_RUNS  = 5

filas_csv = []

X_train, y_train, X_test, y_test, _, _ = cargar_datos(seed=42)
Y_train = one_hot(y_train, 10)


def entrenar_fresco(h, epocas, seed=42, guardar_curva=False):
    """Entrena MLP(h) desde cero. Devuelve (red, acc_final, accs_por_epoca)."""
    red = MLP(n_input=64, n_hidden=h, n_output=10, seed=seed)
    rng = np.random.default_rng(seed)
    accs = []
    for _ in range(epocas):
        for Xb, Yb in iterar_batches(X_train, Y_train, B, rng):
            red.forward(Xb)
            red.sgd_step(red.backward(Yb), LR)
        if guardar_curva:
            accs.append(exactitud(red, X_test, y_test))
    if not guardar_curva:
        accs.append(exactitud(red, X_test, y_test))
    return red, accs[-1], accs


# ==================================================================== #
# PASO 1: entrenamiento base — h=2 y h=4, 200 épocas
# ==================================================================== #
print("=== Paso 1: entrenamiento base — h=2 y h=4 (200 épocas) ===")

resultados_p1 = {}
for h_eval in [H2, H]:
    _, acc, _ = entrenar_fresco(h_eval, E_BASE)
    supera = acc > 0.85
    print(f"  h={h_eval} | acc_test={acc:.4f} | supera 85%: {supera}")
    resultados_p1[h_eval] = acc
    filas_csv.append(("paso1", h_eval, "acc_test_200ep", acc))
    filas_csv.append(("paso1", h_eval, "supera_85",      int(supera)))

# Red h=4 entrenada con curva (para figuras posteriores)
red_h4, acc_200, curva_200 = entrenar_fresco(H, E_BASE, guardar_curva=True)
print(f"\n  Modelo h={H} listo (acc={acc_200:.4f})")

# ==================================================================== #
# PASO 2: hard mining y poda sobre h=4
# ==================================================================== #
print(f"\n=== Paso 2: hard mining y poda sobre h={H} ===")

# 2a. Hard mining vs uniforme (60 épocas)
print("  Hard mining vs uniforme (60 épocas)…")
accs_uni = entrenar_por_epocas(n_hidden=H, lr=LR, epochs=60, batch_size=B, seed=42)
accs_hm  = entrenar_hardmining(n_hidden=H, lr=LR, epochs=60, batch_size=B,
                                top_pct=0.20, seed=42)
acc_uni_final = accs_uni[-1]
acc_hm_final  = accs_hm[-1]
delta_hm = acc_hm_final - acc_uni_final
print(f"    Uniforme : {acc_uni_final:.4f}")
print(f"    Hard mining: {acc_hm_final:.4f}  (delta = {delta_hm:+.4f})")
filas_csv.append(("paso2_hardmining", H, "acc_uniforme_60ep",   acc_uni_final))
filas_csv.append(("paso2_hardmining", H, "acc_hardmining_60ep", acc_hm_final))
filas_csv.append(("paso2_hardmining", H, "delta",               delta_hm))

# 2b. Poda por magnitud sobre red_h4 entrenada (200 épocas)
print("  Poda por magnitud…")
ps = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
N_pesos = red_h4.W1.size + red_h4.W2.size
print(f"    N pesos total (W1+W2): {N_pesos}")
for p in ps:
    r = copy.deepcopy(red_h4)
    sp = podar_por_magnitud(r, p)
    acc_p = exactitud(r, X_test, y_test)
    print(f"    p={p:.1f} | sparsity={sp:.3f} | acc={acc_p:.4f}")
    filas_csv.append(("paso2_poda", p, "sparsity", sp))
    filas_csv.append(("paso2_poda", p, "acc_test", acc_p))

# ==================================================================== #
# PASO 3: 5 corridas × 10 000 épocas
# ==================================================================== #
print(f"\n=== Paso 3: {N_RUNS} corridas × {E_LARGO} épocas (h={H}) ===")

accs_largo = []
curva_largo = None  # guardamos una curva (seed=0) para la figura

for s in range(N_RUNS):
    t0 = time.perf_counter()
    guardar = (s == 0)
    red_s, acc_s, curva_s = entrenar_fresco(H, E_LARGO, seed=s,
                                             guardar_curva=guardar)
    t = time.perf_counter() - t0
    accs_largo.append(acc_s)
    if guardar:
        curva_largo = curva_s
    print(f"  semilla {s} | acc={acc_s:.4f} | {t:.1f} s")
    filas_csv.append(("paso3", s, "acc_10000ep", acc_s))

media_largo = float(np.mean(accs_largo))
std_largo   = float(np.std(accs_largo))
print(f"\n  10 000 épocas: {media_largo:.4f} ± {std_largo:.4f}")
print(f"     200 épocas: {acc_200:.4f}")
print(f"  delta = {media_largo - acc_200:+.4f}  "
      f"({'mejora' if media_largo > acc_200 else 'sin mejora / regresion'})")
filas_csv.append(("paso3_resumen", 0, "media_10000ep", media_largo))
filas_csv.append(("paso3_resumen", 0, "std_10000ep",   std_largo))
filas_csv.append(("paso3_resumen", 0, "acc_200ep",     acc_200))
filas_csv.append(("paso3_resumen", 0, "delta_10000_vs_200", media_largo - acc_200))

# ==================================================================== #
# Guardar CSV
# ==================================================================== #
with open(CSV_OUT, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["paso", "param", "metrica", "valor"])
    for fila in filas_csv:
        w.writerow(fila)
print(f"\nCSV guardado en {CSV_OUT}")

# ==================================================================== #
# Figura: convergencia del protocolo
# ==================================================================== #
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# Panel izquierdo: curva de 200 épocas (convergencia)
ax = axes[0]
ep200 = list(range(1, E_BASE + 1))
ax.plot(ep200, [a * 100 for a in curva_200], color="steelblue",
        linewidth=1.8, label=f"h={H}, 200 épocas")
ax.axhline(85, color="crimson", linestyle="-.", linewidth=1.2,
           label="Meta 85 %")
ax.axhline(acc_200 * 100, color="steelblue", linestyle="--",
           alpha=0.5, label=f"Final: {acc_200*100:.1f}%")
ax.set_xlabel("Época")
ax.set_ylabel("Exactitud en test (%)")
ax.set_title(f"Convergencia — h={H}, 200 épocas")
ax.set_ylim(50, 100)
ax.legend(fontsize=8)

# Panel derecho: curva larga (seed=0) mostrando plateau
ax = axes[1]
# Submuestra para que el plot sea manejable (cada 50 épocas)
paso = 50
ep_sub = list(range(paso, E_LARGO + 1, paso))
acc_sub = [curva_largo[i - 1] * 100 for i in ep_sub]

ax.plot(ep_sub, acc_sub, color="steelblue", linewidth=1.2,
        label=f"h={H}, 10 000 épocas (seed=0)")
ax.axvline(E_BASE, color="gray", linestyle=":", linewidth=1.2,
           label=f"200 épocas (= {acc_200*100:.1f}%)")
ax.axhline(media_largo * 100, color="darkorange", linestyle="--",
           label=f"Media 5 corridas: {media_largo*100:.1f}%")
ax.fill_between(ep_sub,
                (media_largo - std_largo) * 100,
                (media_largo + std_largo) * 100,
                alpha=0.15, color="darkorange", label=f"±1σ = {std_largo*100:.2f} pp")
ax.axhline(85, color="crimson", linestyle="-.", linewidth=1.2, label="Meta 85 %")
ax.set_xlabel("Época")
ax.set_ylabel("Exactitud en test (%)")
ax.set_title(f"Plateau tras 200 épocas — h={H}")
ax.set_ylim(50, 100)
ax.legend(fontsize=7)

plt.tight_layout()
ruta_fig = os.path.join(DIR_FIG, "protocolo_convergencia.png")
plt.savefig(ruta_fig, dpi=150)
plt.close()
print(f"Figura: {ruta_fig}")
print("\nListo.")
