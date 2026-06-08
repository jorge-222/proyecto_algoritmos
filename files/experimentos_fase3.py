"""
Experimentos de la Fase 3 (RA3).

Benchmarks:
  1. Cola vs generador   — tiempo de epoca
  2. Hash vs recomputing — tiempo de epoca (hard mining)
  3. Poda — exactitud vs sparsity
  4. Poda — pesos no nulos vs sparsity

Salidas:
  ../figuras/f3_cola_vs_gen.png
  ../figuras/f3_hash_vs_recomp.png
  ../figuras/f3_poda_exactitud.png
  ../figuras/f3_poda_memoria.png
  ../resultados_fase3.csv
"""

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cola_lotes import medir_tiempos_cola_vs_gen
from hash_perdidas import medir_tiempos_hash_vs_recomp
from poda import experimento_poda
from data import cargar_datos
from train import entrenar

BASE = os.path.dirname(os.path.abspath(__file__))
DIR_FIG = os.path.join(BASE, "..", "figuras")
CSV_PATH = os.path.join(BASE, "..", "resultados_fase3.csv")
os.makedirs(DIR_FIG, exist_ok=True)

filas_csv = []


def guardar(nombre):
    ruta = os.path.join(DIR_FIG, nombre)
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()
    print(f"  Figura: {ruta}")


# ==================================================================== #
# 1. Cola vs generador
# ==================================================================== #
print("=== Experimento 1: cola vs generador ===")
t_cola, t_gen = medir_tiempos_cola_vs_gen(n_hidden=4, epochs=40)

media_cola = float(np.mean(t_cola)) * 1e3
media_gen  = float(np.mean(t_gen))  * 1e3
print(f"  Media cola     : {media_cola:.3f} ms/epoca")
print(f"  Media generador: {media_gen:.3f} ms/epoca")
print(f"  Diferencia     : {abs(media_cola - media_gen):.3f} ms")

for ep, (tc, tg) in enumerate(zip(t_cola, t_gen), 1):
    filas_csv.append(("cola_vs_gen", ep, "cola",      tc))
    filas_csv.append(("cola_vs_gen", ep, "generador", tg))

epocas = list(range(1, len(t_cola) + 1))
fig, ax = plt.subplots()
ax.plot(epocas, [t * 1e3 for t in t_cola], alpha=0.7, color="steelblue",
        label=f"ColaDeLotes  (media {media_cola:.1f} ms)")
ax.plot(epocas, [t * 1e3 for t in t_gen],  alpha=0.7, color="tomato",
        label=f"Generador    (media {media_gen:.1f} ms)")
ax.set_xlabel("Época")
ax.set_ylabel("Tiempo de época (ms)")
ax.set_title("Cola de lotes vs generador — tiempo por época")
ax.legend()
guardar("f3_cola_vs_gen.png")

# ==================================================================== #
# 2. Hash vs recomputing (hard mining)
# ==================================================================== #
print("\n=== Experimento 2: hash vs recomputing ===")
t_hash, t_recomp = medir_tiempos_hash_vs_recomp(n_hidden=4, epochs=40)

media_hash   = float(np.mean(t_hash))   * 1e3
media_recomp = float(np.mean(t_recomp)) * 1e3
ahorro_pct   = (media_recomp - media_hash) / media_recomp * 100
print(f"  Media hash       : {media_hash:.3f} ms/epoca")
print(f"  Media recomputing: {media_recomp:.3f} ms/epoca")
print(f"  Ahorro del hash  : {ahorro_pct:.1f}%")

for ep, (th, tr) in enumerate(zip(t_hash, t_recomp), 1):
    filas_csv.append(("hash_vs_recomp", ep, "hash",       th))
    filas_csv.append(("hash_vs_recomp", ep, "recomputing", tr))

epocas = list(range(1, len(t_hash) + 1))
fig, ax = plt.subplots()
ax.plot(epocas, [t * 1e3 for t in t_hash],   alpha=0.7, color="steelblue",
        label=f"Hash (media {media_hash:.1f} ms)")
ax.plot(epocas, [t * 1e3 for t in t_recomp], alpha=0.7, color="tomato",
        label=f"Recomputing (media {media_recomp:.1f} ms)")
ax.set_xlabel("Época")
ax.set_ylabel("Tiempo de época (ms)")
ax.set_title("Hash de pérdidas vs recomputing — tiempo por época")
ax.legend()
guardar("f3_hash_vs_recomp.png")

# ==================================================================== #
# 3 + 4. Poda: exactitud y memoria vs sparsity
# ==================================================================== #
print("\n=== Experimento 3+4: poda ===")

red_base, acc_base, _ = entrenar(n_hidden=4, lr=0.1, epochs=200,
                                  batch_size=32, verbose=False)
_, _, X_test, y_test, _, _ = cargar_datos(seed=42)

ps = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
sparsities, nnulos, accs = experimento_poda(red_base, X_test, y_test, ps)

N_total = red_base.W1.size + red_base.W2.size
print(f"  Exactitud sin poda: {acc_base:.4f}")
for p, sp, nn, acc in zip(ps, sparsities, nnulos, accs):
    print(f"  p={p:.1f} | sparsity={sp:.3f} | no-nulos={nn}/{N_total} | acc={acc:.4f}")
    filas_csv.append(("poda", p, "exactitud",  acc))
    filas_csv.append(("poda", p, "no_nulos",   nn))
    filas_csv.append(("poda", p, "sparsity",   sp))

# Figura: exactitud vs sparsity
fig, ax = plt.subplots()
ax.plot([s * 100 for s in sparsities], accs, "o-", color="steelblue")
ax.axhline(acc_base, linestyle="--", color="gray", alpha=0.6, label=f"sin poda ({acc_base:.4f})")
ax.set_xlabel("Sparsity (%)")
ax.set_ylabel("Exactitud en test")
ax.set_title("Exactitud vs sparsity de poda por magnitud")
ax.legend()
guardar("f3_poda_exactitud.png")

# Figura: pesos no nulos vs sparsity
fig, ax = plt.subplots()
ax.plot([s * 100 for s in sparsities], nnulos, "o-", color="mediumseagreen")
ax.set_xlabel("Sparsity (%)")
ax.set_ylabel("Pesos no nulos (proxy de memoria)")
ax.set_title("Pesos no nulos vs sparsity")
guardar("f3_poda_memoria.png")

# ==================================================================== #
# Guardar CSV
# ==================================================================== #
with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["experimento", "param_valor", "metodo", "medicion"])
    for fila in filas_csv:
        w.writerow(fila)
print(f"\nCSV guardado en {CSV_PATH}")
print("Listo.")
