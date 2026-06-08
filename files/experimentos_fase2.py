"""
Experimentos de escalado para la Fase 2 (RA2).

Benchmarks:
  1. Tiempo vs n — mediana: quickselect O(n) vs sort O(n log n)
  2. Tiempo vs n — top-k:   heap O(n log k) vs sort O(n log n)  [k=10 fijo]
  3. Tiempo vs k — top-k:   heap vs sort                         [n=10000 fijo]
  4. Hard mining:            exactitud por epoca, con y sin hard mining

Salidas:
  ../figuras/f2_mediana_vs_n.png
  ../figuras/f2_topk_vs_n.png
  ../figuras/f2_topk_vs_k.png
  ../figuras/f2_hardmining.png
  ../resultados_fase2.csv
"""

import time
import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from seleccion import (mediana_quickselect, top_k_indices_heap,
                       top_k_indices_sort)
from train_hardmining import entrenar_por_epocas, entrenar_hardmining

BASE = os.path.dirname(os.path.abspath(__file__))
DIR_FIG = os.path.join(BASE, "..", "figuras")
CSV_PATH = os.path.join(BASE, "..", "resultados_fase2.csv")
os.makedirs(DIR_FIG, exist_ok=True)

filas_csv = []   # (experimento, param, metodo, valor)

RNG = np.random.default_rng(7)


def medir(fn, *args, reps=3):
    """Ejecuta fn(*args) `reps` veces y devuelve el tiempo minimo (segundos)."""
    tiempos = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(*args)
        tiempos.append(time.perf_counter() - t0)
    return min(tiempos)


def guardar(nombre):
    ruta = os.path.join(DIR_FIG, nombre)
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()
    print(f"  Figura: {ruta}")


# ==================================================================== #
# 1. Mediana: quickselect vs sort, variando n
# ==================================================================== #
print("=== Experimento 1: mediana vs n ===")
ns_med = [500, 1000, 2000, 5000, 10000, 20000, 50000]
t_qs, t_sort_med = [], []

for n in ns_med:
    arr = RNG.standard_normal(n)
    reps = max(1, 5000 // n)

    tq = medir(mediana_quickselect, arr, reps=reps)
    ts = medir(lambda a: float(np.sort(a)[len(a) // 2]), arr, reps=reps)
    t_qs.append(tq)
    t_sort_med.append(ts)
    filas_csv.append(("mediana_vs_n", n, "quickselect", tq))
    filas_csv.append(("mediana_vs_n", n, "sort", ts))
    print(f"  n={n:6d} | qs={tq*1e3:8.3f} ms | sort={ts*1e3:8.3f} ms")

fig, ax = plt.subplots()
ax.plot(ns_med, [t * 1e3 for t in t_qs], "o-", color="steelblue",
        label="quickselect  O(n)")
ax.plot(ns_med, [t * 1e3 for t in t_sort_med], "s--", color="tomato",
        label="sort + index  O(n log n)")
ax.set_xlabel("Tamaño del array n")
ax.set_ylabel("Tiempo mínimo (ms)")
ax.set_title("Mediana: quickselect vs sort")
ax.legend()
guardar("f2_mediana_vs_n.png")

# ==================================================================== #
# 2. Top-k: heap vs sort, variando n  (k=10 fijo)
# ==================================================================== #
print("\n=== Experimento 2: top-k vs n  (k=10) ===")
ns_topk = [500, 1000, 2000, 5000, 10000, 20000, 50000]
K_FIJO = 10
t_heap_n, t_sort_n = [], []

for n in ns_topk:
    losses = RNG.uniform(0, 5, size=n)
    reps = max(1, 5000 // n)

    th = medir(top_k_indices_heap, losses, K_FIJO, reps=reps)
    ts = medir(top_k_indices_sort, losses, K_FIJO, reps=reps)
    t_heap_n.append(th)
    t_sort_n.append(ts)
    filas_csv.append(("topk_vs_n", n, "heap", th))
    filas_csv.append(("topk_vs_n", n, "sort", ts))
    print(f"  n={n:6d} | heap={th*1e3:8.3f} ms | sort={ts*1e3:8.3f} ms")

fig, ax = plt.subplots()
ax.plot(ns_topk, [t * 1e3 for t in t_heap_n], "o-", color="steelblue",
        label=f"heap  O(n log k), k={K_FIJO}")
ax.plot(ns_topk, [t * 1e3 for t in t_sort_n], "s--", color="tomato",
        label="sort  O(n log n)")
ax.set_xlabel("Tamaño del array n")
ax.set_ylabel("Tiempo mínimo (ms)")
ax.set_title(f"Top-k: heap vs sort  (k={K_FIJO} fijo)")
ax.legend()
guardar("f2_topk_vs_n.png")

# ==================================================================== #
# 3. Top-k: heap vs sort, variando k  (n=10000 fijo)
# ==================================================================== #
print("\n=== Experimento 3: top-k vs k  (n=10000) ===")
N_FIJO = 10000
ks = [1, 5, 10, 50, 100, 500, 1000, 3000]
losses_fijo = RNG.uniform(0, 5, size=N_FIJO)
t_heap_k, t_sort_k = [], []

for k in ks:
    reps = max(1, 500 // k)
    th = medir(top_k_indices_heap, losses_fijo, k, reps=reps)
    ts = medir(top_k_indices_sort, losses_fijo, k, reps=reps)
    t_heap_k.append(th)
    t_sort_k.append(ts)
    filas_csv.append(("topk_vs_k", k, "heap", th))
    filas_csv.append(("topk_vs_k", k, "sort", ts))
    print(f"  k={k:5d} | heap={th*1e3:8.3f} ms | sort={ts*1e3:8.3f} ms")

fig, ax = plt.subplots()
ax.plot(ks, [t * 1e3 for t in t_heap_k], "o-", color="steelblue",
        label="heap  O(n log k)")
ax.plot(ks, [t * 1e3 for t in t_sort_k], "s--", color="tomato",
        label="sort  O(n log n)")
ax.set_xlabel("k (número de elementos top)")
ax.set_ylabel("Tiempo mínimo (ms)")
ax.set_title(f"Top-k: heap vs sort  (n={N_FIJO} fijo)")
ax.legend()
guardar("f2_topk_vs_k.png")

# ==================================================================== #
# 4. Hard mining: exactitud por epoca
# ==================================================================== #
print("\n=== Experimento 4: hard mining ===")
EPOCHS = 60
accs_normal = entrenar_por_epocas(n_hidden=4, epochs=EPOCHS)
print("  entrenamiento normal completado")
accs_hard = entrenar_hardmining(n_hidden=4, epochs=EPOCHS, top_pct=0.20)
print("  entrenamiento con hard mining completado")

for ep, (an, ah) in enumerate(zip(accs_normal, accs_hard), 1):
    filas_csv.append(("hardmining", ep, "normal", an))
    filas_csv.append(("hardmining", ep, "hardmining", ah))

print(f"  Exactitud final — normal: {accs_normal[-1]:.4f}  "
      f"| hard mining: {accs_hard[-1]:.4f}")

fig, ax = plt.subplots()
epocas = list(range(1, EPOCHS + 1))
ax.plot(epocas, accs_normal, "-", color="steelblue", label="sin hard mining")
ax.plot(epocas, accs_hard, "--", color="darkorange", label="con hard mining (top 20%)")
ax.set_xlabel("Época")
ax.set_ylabel("Exactitud en test")
ax.set_title("Hard mining vs entrenamiento uniforme")
ax.legend()
guardar("f2_hardmining.png")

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
