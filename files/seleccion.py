"""
Modulo de seleccion y ordenamiento para la Fase 2 (RA2).

Implementaciones desde cero — sin np.partition, np.median ni sorted:
  - quickselect(arr, k)           k-esimo menor, 0-indexado, pivote aleatorio
  - mediana_quickselect(arr)      mediana via quickselect
  - top_k_indices_heap(losses, k) k mayores con min-heap  → O(n log k)
  - top_k_indices_sort(losses, k) k mayores ordenando todo → O(n log n)
"""

import random
import heapq

import numpy as np


# --------------------------------------------------------------------------- #
# Quickselect
# --------------------------------------------------------------------------- #

def _partition(a, lo, hi):
    """Lomuto con pivote aleatorio. Coloca el pivote en su posicion final."""
    p = random.randint(lo, hi)
    a[p], a[hi] = a[hi], a[p]
    pivot = a[hi]
    i = lo - 1
    for j in range(lo, hi):
        if a[j] <= pivot:
            i += 1
            a[i], a[j] = a[j], a[i]
    a[i + 1], a[hi] = a[hi], a[i + 1]
    return i + 1


def quickselect(arr, k):
    """
    Devuelve el k-esimo elemento menor de arr (0-indexado).
    No modifica el array original.
    Complejidad: O(n) promedio, O(n^2) peor caso.
    """
    a = list(arr)
    lo, hi = 0, len(a) - 1
    while lo < hi:
        pivot_pos = _partition(a, lo, hi)
        if pivot_pos == k:
            return a[pivot_pos]
        elif k < pivot_pos:
            hi = pivot_pos - 1
        else:
            lo = pivot_pos + 1
    return a[lo]


def mediana_quickselect(arr):
    """
    Mediana de arr via quickselect.
    Para n par: promedio de los dos elementos centrales.
    """
    n = len(arr)
    mid = n // 2
    if n % 2 == 1:
        return float(quickselect(arr, mid))
    return (quickselect(arr, mid - 1) + quickselect(arr, mid)) / 2.0


# --------------------------------------------------------------------------- #
# Top-k por perdida
# --------------------------------------------------------------------------- #

def top_k_indices_heap(losses, k):
    """
    Devuelve los indices de las k mayores perdidas usando un min-heap de
    tamano k (heapq). Complejidad: O(n log k).
    """
    heap = []
    for i, loss in enumerate(losses):
        heapq.heappush(heap, (loss, i))
        if len(heap) > k:
            heapq.heappop(heap)
    return [idx for _, idx in heap]


def top_k_indices_sort(losses, k):
    """
    Devuelve los indices de las k mayores perdidas ordenando todo el array.
    Complejidad: O(n log n).
    """
    return list(np.argsort(losses)[-k:])
