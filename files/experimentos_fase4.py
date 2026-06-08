"""
Experimentos y comparacion final — Fase 4 (RA4).

Benchmarks:
  1. k-NN: exactitud vs k
  2. Ordenamiento: heapsort vs quicksort vs np.sort, variando n
  3. Comparacion final: MLP vs k-NN (exactitud, tiempos, memoria)

Salidas:
  ../figuras/f4_knn_vs_k.png
  ../figuras/f4_sorts_vs_n.png
  ../figuras/f4_comparacion_final.png
  ../resultados_fase4.csv
"""

import csv
import os
import time
import copy

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import cargar_datos
from train import entrenar, exactitud as exactitud_mlp
from knn import KNN
from ordenamiento import heapsort, quicksort

BASE = os.path.dirname(os.path.abspath(__file__))
DIR_FIG = os.path.join(BASE, "..", "figuras")
CSV_PATH = os.path.join(BASE, "..", "resultados_fase4.csv")
os.makedirs(DIR_FIG, exist_ok=True)

filas_csv = []
RNG_EXP = np.random.default_rng(13)


def guardar(nombre):
    ruta = os.path.join(DIR_FIG, nombre)
    plt.tight_layout()
    plt.savefig(ruta, dpi=150)
    plt.close()
    print(f"  Figura: {ruta}")


def medir(fn, *args, reps=3):
    tiempos = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn(*args)
        tiempos.append(time.perf_counter() - t0)
    return min(tiempos)


# ================================================================== #
# 1. k-NN: exactitud vs k
# ================================================================== #
print("=== Experimento 1: k-NN exactitud vs k ===")
X_train, y_train, X_test, y_test, _, _ = cargar_datos(seed=42)

ks = [1, 3, 5, 7]
accs_knn, tiempos_knn = [], []

for k in ks:
    clf = KNN(k=k)
    clf.fit(X_train, y_train)
    t0 = time.perf_counter()
    acc = clf.score(X_test, y_test)
    t_pred = time.perf_counter() - t0
    accs_knn.append(acc)
    tiempos_knn.append(t_pred)
    filas_csv.append(("knn_vs_k", k, "exactitud",     acc))
    filas_csv.append(("knn_vs_k", k, "tiempo_pred_s", t_pred))
    print(f"  k={k} | acc={acc:.4f} | predict={t_pred:.3f} s")

fig, ax1 = plt.subplots()
color_acc, color_t = "steelblue", "darkorange"
ax1.bar([str(k) for k in ks], accs_knn, color=color_acc, alpha=0.7)
ax1.set_ylim(0.95, 1.0)
ax1.set_xlabel("k vecinos")
ax1.set_ylabel("Exactitud en test", color=color_acc)
ax1.tick_params(axis="y", labelcolor=color_acc)
ax2 = ax1.twinx()
ax2.plot([str(k) for k in ks], tiempos_knn, "o--", color=color_t, linewidth=2)
ax2.set_ylabel("Tiempo de predicción (s)", color=color_t)
ax2.tick_params(axis="y", labelcolor=color_t)
ax1.set_title("k-NN: exactitud y tiempo de predicción vs k")
guardar("f4_knn_vs_k.png")

# ================================================================== #
# 2. Ordenamiento: heapsort vs quicksort vs np.sort, variando n
# ================================================================== #
print("\n=== Experimento 2: ordenamiento vs n ===")
ns_sort = [100, 500, 1000, 2000, 5000]
t_heap, t_quick, t_np = [], [], []

for n in ns_sort:
    arr = RNG_EXP.standard_normal(n)
    reps = max(1, min(10, 2000 // n))

    th  = medir(heapsort,  arr, reps=reps)
    tq  = medir(quicksort, arr, reps=reps)
    tn  = medir(np.sort,   arr, reps=reps)
    t_heap.append(th)
    t_quick.append(tq)
    t_np.append(tn)
    filas_csv.append(("sorts_vs_n", n, "heapsort",  th))
    filas_csv.append(("sorts_vs_n", n, "quicksort", tq))
    filas_csv.append(("sorts_vs_n", n, "np_sort",   tn))
    print(f"  n={n:5d} | heap={th*1e3:7.2f} ms | quick={tq*1e3:7.2f} ms "
          f"| np={tn*1e3:6.3f} ms")

fig, ax = plt.subplots()
ax.plot(ns_sort, [t * 1e3 for t in t_heap],  "o-",  color="steelblue",
        label="heapsort  Θ(n log n)")
ax.plot(ns_sort, [t * 1e3 for t in t_quick], "s--", color="darkorange",
        label="quicksort  Θ(n log n) prom.")
ax.plot(ns_sort, [t * 1e3 for t in t_np],    "^:",  color="mediumseagreen",
        label="np.sort  (C optimizado)")
ax.set_xlabel("Tamaño del array n")
ax.set_ylabel("Tiempo mínimo (ms)")
ax.set_title("Heapsort vs Quicksort vs np.sort")
ax.legend()
guardar("f4_sorts_vs_n.png")

# ================================================================== #
# 3. Comparacion final MLP vs k-NN
# ================================================================== #
print("\n=== Experimento 3: comparacion final MLP vs k-NN ===")

# --- MLP ---
print("  Entrenando MLP (h=4, modelo del protocolo)...")
t0 = time.perf_counter()
red, acc_mlp, _ = entrenar(n_hidden=4, lr=0.1, epochs=200,
                            batch_size=32, verbose=False)
t_train_mlp = time.perf_counter() - t0

t0 = time.perf_counter()
_ = red.predict(X_test)
t_pred_mlp = time.perf_counter() - t0

mem_mlp_params = red.W1.size + red.W2.size + red.b1.size + red.b2.size
mem_mlp_bytes  = (red.W1.nbytes + red.W2.nbytes
                  + red.b1.nbytes + red.b2.nbytes)

# --- k-NN (mejor k de Exp 1) ---
best_k = ks[int(np.argmax(accs_knn))]
clf_best = KNN(k=best_k)
clf_best.fit(X_train, y_train)

t0 = time.perf_counter()
acc_knn_best = clf_best.score(X_test, y_test)
t_pred_knn = time.perf_counter() - t0

mem_knn_bytes = clf_best.memoria_bytes()

print(f"  MLP  : acc={acc_mlp:.4f} | train={t_train_mlp:.3f}s "
      f"| predict={t_pred_mlp*1e3:.2f}ms | {mem_mlp_params} params "
      f"({mem_mlp_bytes/1024:.1f} KB)")
print(f"  k-NN : acc={acc_knn_best:.4f} | train=0s "
      f"| predict={t_pred_knn:.3f}s | {mem_knn_bytes//8} valores "
      f"({mem_knn_bytes/1024:.1f} KB)")

for nombre, acc, t_tr, t_pr, mem in [
    ("mlp",  acc_mlp,      t_train_mlp,  t_pred_mlp,  mem_mlp_bytes),
    ("knn",  acc_knn_best, 0.0,          t_pred_knn,  mem_knn_bytes),
]:
    filas_csv.append(("comparacion", nombre, "exactitud",      acc))
    filas_csv.append(("comparacion", nombre, "tiempo_train_s", t_tr))
    filas_csv.append(("comparacion", nombre, "tiempo_pred_s",  t_pr))
    filas_csv.append(("comparacion", nombre, "memoria_bytes",  mem))

# Grafica de comparacion (barras dobles)
fig, axes = plt.subplots(1, 3, figsize=(11, 4))
modelos = ["MLP", f"k-NN (k={best_k})"]
colores = ["steelblue", "darkorange"]

axes[0].bar(modelos, [acc_mlp, acc_knn_best], color=colores, alpha=0.8)
axes[0].set_ylim(0.95, 1.0)
axes[0].set_title("Exactitud test")
axes[0].set_ylabel("Exactitud")

axes[1].bar(modelos, [t_pred_mlp * 1e3, t_pred_knn * 1e3],
            color=colores, alpha=0.8)
axes[1].set_title("Tiempo predicción (ms)")
axes[1].set_ylabel("ms (escala log)")
axes[1].set_yscale("log")

axes[2].bar(modelos, [mem_mlp_bytes / 1024, mem_knn_bytes / 1024],
            color=colores, alpha=0.8)
axes[2].set_title("Memoria (KB)")
axes[2].set_ylabel("KB")

guardar("f4_comparacion_final.png")

# ================================================================== #
# Guardar CSV
# ================================================================== #
with open(CSV_PATH, "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["experimento", "param_valor", "metodo", "medicion"])
    for fila in filas_csv:
        w.writerow(fila)
print(f"\nCSV guardado en {CSV_PATH}")
print("Listo.")
