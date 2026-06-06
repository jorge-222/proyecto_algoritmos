"""
Heapsort y Quicksort implementados desde cero para la Fase 4 (RA4).

Heapsort:
  - Construye un max-heap in-place con la tecnica de Floyd (O(n)).
  - Extrae el maximo repetidamente: O(n log n), Theta(n log n) siempre.
  - sift_down iterativo para evitar el limite de recursion de Python.

Quicksort:
  - Pivote aleatorio (Lomuto) para evitar el peor caso O(n^2) en arrays
    casi ordenados.
  - Iterativo con pila explicita para evitar el limite de recursion.
  - Complejidad: Theta(n log n) promedio, O(n^2) peor caso.

Ambos trabajan sobre listas de Python (no ndarrays) y devuelven una
lista ordenada sin modificar el original.
"""

import random


# --------------------------------------------------------------------------- #
# Heapsort
# --------------------------------------------------------------------------- #

def _sift_down(a, n, i):
    """Restaura la propiedad de max-heap para el subárbol raizado en i."""
    while True:
        largest = i
        left  = 2 * i + 1
        right = 2 * i + 2
        if left  < n and a[left]  > a[largest]:
            largest = left
        if right < n and a[right] > a[largest]:
            largest = right
        if largest == i:
            break
        a[i], a[largest] = a[largest], a[i]
        i = largest


def heapsort(arr):
    """
    Ordena arr de menor a mayor. Devuelve nueva lista.
    Complejidad: Theta(n log n) en todos los casos.
    """
    a = list(arr)
    n = len(a)
    # Construccion del max-heap (Floyd): O(n)
    for i in range(n // 2 - 1, -1, -1):
        _sift_down(a, n, i)
    # Extraccion ordenada: O(n log n)
    for end in range(n - 1, 0, -1):
        a[0], a[end] = a[end], a[0]
        _sift_down(a, end, 0)
    return a


# --------------------------------------------------------------------------- #
# Quicksort
# --------------------------------------------------------------------------- #

def _qs_partition(a, lo, hi):
    """Particion de Lomuto con pivote aleatorio."""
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


def quicksort(arr):
    """
    Ordena arr de menor a mayor. Devuelve nueva lista.
    Complejidad: Theta(n log n) promedio, O(n^2) peor caso.
    Iterativo (pila explicita) para evitar el limite de recursion de Python.
    """
    a = list(arr)
    stack = [(0, len(a) - 1)]
    while stack:
        lo, hi = stack.pop()
        if lo >= hi:
            continue
        p = _qs_partition(a, lo, hi)
        stack.append((lo, p - 1))
        stack.append((p + 1, hi))
    return a
