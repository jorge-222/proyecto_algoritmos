# MLP desde cero — Dígitos 8x8 (primer entregable)

Motor de red neuronal feed-forward implementado **desde cero con NumPy** (sin
frameworks de alto nivel), adaptado para clasificar el dataset de dígitos 8x8 de
scikit-learn (MNIST reducido: 1797 imágenes, 64 features, 10 clases).

Este es el **cimiento (Fase 1)** del proyecto. Sobre él se construyen las fases
siguientes (Quickselect / Método Maestro, estructuras de datos, baselines).

## Qué incluye este entregable

- Núcleo MLP vectorizado por **mini-batches** (forward + backprop + SGD).
- **Chequeo numérico de gradiente** que confirma que el backprop es correcto.
- Entrenamiento que **supera el 85%** en test (≈98.6% con los parámetros por defecto).
- Pruebas unitarias mínimas.

## Requisitos

```
pip install -r requirements.txt
```

(Solo `numpy` para el núcleo; `scikit-learn` se usa únicamente como fuente del
dataset, que viene incluido y no requiere internet.)

## Uso

Entrenar + validar el gradiente:

```
python train.py
```

Solo el chequeo de gradiente:

```
python gradient_check.py
```

Pruebas:

```
python test_mlp.py
```

## Archivos

| Archivo             | Rol                                                            |
| ------------------- | -------------------------------------------------------------- |
| `mlp.py`            | Núcleo de la red (relu, softmax, forward, backprop, SGD).      |
| `data.py`           | Carga de dígitos 8x8, split train/test, estandarización, one-hot. |
| `gradient_check.py` | Chequeo numérico del gradiente (diferencias finitas).          |
| `train.py`          | Entrenamiento con mini-batches y evaluación.                   |
| `test_mlp.py`       | Pruebas unitarias.                                             |

## Hacia las siguientes fases

- **Fase 1 (resto):** los parámetros `n_hidden` (h), `batch_size` (B) y `epochs`
  (E) están expuestos en `entrenar()` para los experimentos de escalado y las
  gráficas tiempo/exactitud vs B, h, E. Falta también la derivación formal Big-O.
- **Fase 2:** Quickselect (mediana), top-k con heap vs sort, hard mining — se
  enganchan a las pérdidas por muestra del loop de entrenamiento.
- **Fase 3:** cola de lotes, hash de pérdidas, heap/BST para poda.
- **Fase 4:** baseline k-NN y Heapsort/Quicksort, comparación final.
