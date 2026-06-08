# Informe del Proyecto — Red Neuronal MLP desde cero

---

## Fase 1 — MLP sobre dígitos 8×8 (RA1)

### 1. Problema y dataset

Se clasifica el dataset de dígitos manuscritos 8×8 de scikit-learn
(`load_digits`), un MNIST reducido incluido en la librería (no requiere internet).

| Magnitud | Valor |
|---|---|
| Total de muestras | 1 797 |
| **n\_train** | **1 438** (80 %) |
| n\_test | 359 (20 %) |
| Dimensión de entrada **d** | **64** (píxeles aplanados) |
| Clases **k** | **10** (dígitos 0–9) |
| Rango de valores | 0–16 (escala de grises) |

Las entradas se estandarizan con media y desviación calculadas **solo sobre
el conjunto de entrenamiento** (sin fuga de información hacia test).

---

### 2. Arquitectura del modelo

```
Entrada (d=64)  →  Capa oculta (h neuronas, ReLU)  →  Salida (k=10, Softmax)
```

- **Modelo elegido por el protocolo:** h = 4 (mínimo que supera el 85 % con 200 épocas).
- **Inicialización He** para W1 y W2 (apropiada para ReLU).
- **Pérdida:** entropía cruzada promediada sobre el batch.
- **Optimizador:** SGD con mini-batches barajados en cada época.

Número de parámetros en función de h:

```
|θ| = d·h + h + h·k + k  =  64h + h + 10h + 10  =  75h + 10
```

| h | \|θ\| |
|---|---|
| 2 | 160 |
| 4 | 310 |
| 8 | 610 |
| 16 | 1 210 |
| 32 | 2 410 |
| 64 | 4 810 |

Con **h = 4**: W1 tiene forma (64×4 = 256), W2 (4×10 = 40), total **310 parámetros**.

---

### 3. Complejidad temporal

**Forward (un batch de tamaño B):**

- Capa 1: `X @ W1` → Θ(B·d·h)
- Capa 2: `A1 @ W2` → Θ(B·h·k)
- Total forward: **Θ(B·h·(d+k))**

**Backward (un batch):**

- Gradientes de W2: `A1ᵀ @ dZ2` → Θ(B·h·k)
- Gradientes de W1: `Xᵀ @ dZ1` → Θ(B·d·h)
- Total backward: **Θ(B·h·(d+k))**

**Por época completa** (⌈n/B⌉ batches):

```
⌈n/B⌉ × Θ(B·h·(d+k))  =  Θ(n·h·(d+k))
```

El tamaño de batch **se cancela**: el trabajo aritmético por época no depende de B.

**Total (E épocas):**

$$\boxed{\Theta\bigl(E \cdot n \cdot h \cdot (d + k)\bigr)}$$

---

### 4. Complejidad espacial

| Componente | Tamaño |
|---|---|
| Pesos W1, b1 | Θ(d·h + h) = Θ(d·h) |
| Pesos W2, b2 | Θ(h·k + k) = Θ(h·k) |
| Activaciones del batch (caché) | Θ(B·(d + h + k)) |
| **Total** | **Θ(h·(d+k) + B·(d+h+k))** |

Para el modelo del protocolo (h=4, B=32, d=64, k=10): ~640 valores flotantes,
completamente despreciable en RAM moderna.

---

### 5. Validación del gradiente

Se ejecutó `gradient_check.py` que compara el gradiente analítico de `backward()`
contra diferencias finitas centradas con ε=1×10⁻⁵ sobre todos los parámetros de
una red pequeña (B=5, n\_in=8, n\_h=6, n\_out=4).

| Métrica | Valor |
|---|---|
| Error relativo máximo | **1.34 × 10⁻⁸** |
| Error relativo p99 | **4.85 × 10⁻⁹** |
| Umbral de corrección | < 1×10⁻⁶ |
| Veredicto | ✓ **Backprop correcto** |

El p99 se usa porque ReLU no es diferenciable exactamente en 0 y puede
producir errores aislados en esos puntos frontera.

---

### 6. Experimentos de escalado

Todos los tiempos provienen de `resultados.csv` generado en esta máquina.
Parámetros fijos salvo el que varía: **lr = 0.1**, **seed = 42**.

---

#### 6.1 Tiempo y exactitud vs h  (B=32, E=200)

![Tiempo vs h](figuras/tiempo_vs_h.png)

| h | Tiempo (s) | Exactitud test |
|---|---|---|
| 2 | 0.595 | 0.7103 |
| 3 | 0.590 | 0.7967 |
| **4** | **0.586** | **0.8579** |
| 5 | 0.595 | 0.9164 |
| 6 | 0.617 | 0.9331 |
| 8 | 0.616 | 0.9526 |
| 16 | 0.646 | 0.9694 |
| 32 | 0.701 | 0.9749 |
| 64 | 0.847 | 0.9833 |
| 128 | 1.093 | 0.9833 |
| 256 | 3.103 | 0.9833 |
| 512 | 4.817 | 0.9777 |

**Discusión.** La teoría predice crecimiento lineal Θ(h) en tiempo. El ajuste lineal
confirma esta tendencia. Respecto a exactitud:

- h=2 (71 %) y h=3 (80 %): **no superan el 85 %** — capacidad insuficiente.
- **h=4 (85.79 %): primer h que supera el umbral del 85 %** — límite de capacidad
  satisfecho con el menor coste posible.
- h≥8: rendimiento crece pero con retornos decrecientes; h=64 alcanza el 98.3 %
  y los valores mayores no mejoran (saturation).

**Decisión de diseño (protocolo):** h=4 es el modelo porque es el mínimo que
cumple el criterio del 85 %, con solo 310 parámetros. La brecha entre h=4 (85.8 %)
y h=64 (98.3 %) no es de optimización sino de **capacidad**: el modelo con h=4
ya converge (ver sección 9 — Protocolo), pero no puede representar funciones
de decisión más complejas con tan pocos pesos.

---

#### 6.2 Tiempo y exactitud vs B  (h=4, E=200)

![Tiempo vs B](figuras/tiempo_vs_B.png)

| B | Tiempo (s) | Exactitud test |
|---|---|---|
| 4 | 3.762 | 0.8468 |
| 8 | 1.951 | 0.8691 |
| 16 | 1.056 | 0.8747 |
| 32 | 0.597 | 0.8579 |
| 64 | 0.377 | 0.8496 |
| 128 | 0.263 | 0.7744 |
| 256 | 0.203 | 0.7521 |

**Discusión.** El trabajo aritmético por época no depende de B (B se cancela en
el análisis teórico), pero el tiempo de reloj varía: con B=4 se generan ⌈1438/4⌉=360
llamadas a forward/backward por época, con gran overhead de Python. Con B pequeño
la varianza del gradiente es mayor, lo que ayuda a escapar de mínimos locales (B=8
y B=16 dan mayor exactitud). Para B≥128 el gradiente es muy suave y la red converge
a soluciones peores en 200 épocas.

**Decisión de diseño:** B=32 ofrece buen equilibrio entre velocidad (0.597 s/200 épocas)
y exactitud (85.79 %).

---

#### 6.3 Tiempo y exactitud vs E  (h=4, B=32)

![Tiempo vs E](figuras/tiempo_vs_E.png)

| E | Tiempo (s) | Exactitud test |
|---|---|---|
| 10 | 0.030 | 0.7214 |
| 20 | 0.061 | 0.7409 |
| 40 | 0.122 | 0.7493 |
| 80 | 0.243 | 0.8468 |
| 120 | 0.361 | 0.8524 |
| 160 | 0.477 | 0.8524 |
| 200 | 0.599 | 0.8579 |

**Discusión.** El tiempo crece exactamente de forma **lineal en E**, tal como
predice Θ(E·n·h·(d+k)). La exactitud alcanza el 85 % cerca de E=120 y se estabiliza;
añadir épocas más allá de 200 no mejora el resultado (confirmado por el protocolo
en la sección 9). Esto es un límite de **capacidad** de h=4, no de optimización.

**Decisión de diseño:** E=200 es el mínimo para que h=4 cruce y estabilice el 85 %.

---

#### 6.4 Parámetros del modelo vs h

![Memoria vs h](figuras/memoria_vs_h.png)

El número de parámetros crece linealmente con h (|θ| = 75h + 10), confirmando
la complejidad espacial Θ(h·(d+k)) del modelo. El modelo del protocolo (h=4) tiene
310 parámetros — la configuración más compacta que supera el criterio.

---

### 7. Decisiones de diseño — resumen

| Decisión | Valor elegido | Justificación empírica |
|---|---|---|
| **Neuronas ocultas h** | **4** | Mínimo que supera 85 % (85.79 %); solo 310 params |
| Tamaño de batch B | 32 | Mejor balance tiempo/exactitud para h=4 |
| Épocas E | 200 | Necesario para que h=4 converja al 85 % |
| Activación oculta | ReLU | Inicialización He + gradientes claros |
| Inicialización | He | Apropiada para ReLU, gradientes estables |
| Optimizador | SGD | Suficiente para este dataset; sin estado adicional |

---

## Fase 2 — Selección, ordenamiento y hard mining (RA2)

### 1. Módulos implementados

**`seleccion.py`** — implementaciones desde cero (sin `np.partition`, `np.median`
ni `sorted`):

| Función | Algoritmo | Complejidad |
|---|---|---|
| `quickselect(arr, k)` | Partición Lomuto, pivote aleatorio | O(n) prom., O(n²) peor |
| `mediana_quickselect(arr)` | quickselect en el/los índice(s) central(es) | O(n) prom. |
| `top_k_indices_heap(losses, k)` | Min-heap de tamaño k (heapq) | O(n log k) |
| `top_k_indices_sort(losses, k)` | np.argsort + slicing | O(n log n) |

**`train_hardmining.py`** — entrenamiento con hard mining:
al final de cada época se calcula la pérdida por muestra (`−Σ y·log p`),
se seleccionan con `top_k_indices_heap` las top-20 % muestras de mayor pérdida,
y en la siguiente época se duplican (oversampling).

---

### 2. Método Maestro para Quickselect

#### Caso promedio

Con pivote aleatorio, en cada llamada se espera partir el array por la mitad:

```
T(n) = T(n/2) + Θ(n)
```

Parámetros del Método Maestro: **a = 1**, **b = 2**, **f(n) = Θ(n)**.

```
n^{log_b a} = n^{log_2 1} = n^0 = 1
```

Como f(n) = Θ(n) = Ω(n^{0+ε}) con ε=1, aplica el **Caso 3**:
f(n) crece más rápido que n^{log_b a}. Se verifica la condición de regularidad
(a·f(n/b) = f(n)/2 ≤ c·f(n) para c=1/2 < 1). Por tanto:

$$\boxed{T(n) = \Theta(n)}$$

#### Peor caso

Si el pivote siempre cae en el extremo (array ordenado + pivote=último):

```
T(n) = T(n−1) + Θ(n)  →  Σ_{i=1}^{n} i  =  Θ(n²)
```

El pivote aleatorio hace que el peor caso sea improbable (probabilidad 1/n²
de que ocurra en todas las particiones consecutivas).

---

### 3. Complejidad de top-k

| Algoritmo | Complejidad | Cuándo conviene |
|---|---|---|
| Heap (min-heap tamaño k) | Θ(n log k) | k << n (pocos elementos top) |
| Sort (np.argsort) | Θ(n log n) | k ≈ n o n pequeño |

El heap gana asintóticamente cuando k es pequeño fijo y n crece: el factor
log k es constante mientras que log n crece. En la práctica, `np.argsort`
(implementado en C) supera a la versión Python de heapq hasta valores muy grandes
de n, como muestran los experimentos.

---

### 4. Experimentos empíricos

Todos los tiempos provienen de `resultados_fase2.csv` generado en esta máquina.

---

#### 4.1 Mediana: quickselect vs sort — variando n

![Mediana vs n](figuras/f2_mediana_vs_n.png)

| n | quickselect (ms) | sort (ms) | ratio qs/sort |
|---|---|---|---|
| 500 | 0.198 | 0.004 | 50× |
| 1 000 | 0.432 | 0.007 | 62× |
| 2 000 | 0.859 | 0.014 | 61× |
| 5 000 | 2.579 | 0.052 | 50× |
| 10 000 | 3.841 | 0.087 | 44× |
| 20 000 | 9.461 | 0.189 | 50× |
| 50 000 | 27.201 | 0.507 | 54× |

**Discusión.** Ambas curvas muestran la forma correcta: quickselect crece
aproximadamente lineal (de n=1000 a n=5000, ratio 5×, tiempo sube 6×, coherente
con la constante de Python) mientras que sort crece ligeramente más rápido que
lineal. La diferencia absoluta (~50×) refleja la brecha Python puro vs C
optimizado (`np.sort`), no una diferencia algorítmica. Para n muy grande o
entornos sin NumPy optimizado, quickselect sería la opción correcta.

---

#### 4.2 Top-k: heap vs sort — variando n (k=10 fijo)

![Top-k vs n](figuras/f2_topk_vs_n.png)

| n | heap (ms) | sort (ms) | ratio heap/sort |
|---|---|---|---|
| 500 | 0.235 | 0.011 | 21× |
| 1 000 | 0.472 | 0.019 | 25× |
| 2 000 | 0.954 | 0.038 | 25× |
| 5 000 | 2.417 | 0.098 | 25× |
| 10 000 | 4.805 | 0.217 | 22× |
| 20 000 | 9.616 | 0.475 | 20× |
| 50 000 | 24.174 | 1.240 | 19× |

**Discusión.** Con k=10 fijo, la teoría predice que heap O(n log 10) ≈ O(n)
debería ganar a sort O(n log n). Ambas curvas crecen visiblemente de forma
lineal con n (el log n del sort no domina a estas escalas). La constante de
implementación (C vs Python) es determinante a escala moderada; para n del
orden de decenas de millones el heap Python superaría a np.argsort.

---

#### 4.3 Top-k: heap vs sort — variando k (n=10 000 fijo)

![Top-k vs k](figuras/f2_topk_vs_k.png)

| k | heap (ms) | sort (ms) |
|---|---|---|
| 1 | 2.364 | 0.201 |
| 5 | 3.493 | 0.200 |
| 10 | 4.670 | 0.202 |
| 50 | 6.181 | 0.203 |
| 100 | 6.879 | 0.205 |
| 500 | 8.496 | 0.249 |
| 1 000 | 8.699 | 0.272 |
| 3 000 | 8.279 | 0.353 |

**Discusión.** El tiempo del **sort es casi constante** respecto a k (0.200–0.353 ms),
confirmando que O(n log n) no depende de k. El tiempo del heap crece con log k
como predice la teoría. Cuando k → n, heap se iguala a sort; cuando k << n,
heap necesita menos trabajo por inserción.

---

#### 4.4 Hard mining vs entrenamiento uniforme (h=4)

![Hard mining](figuras/f2_hardmining.png)

| Métrica | Uniforme | Hard mining (top 20 %) |
|---|---|---|
| Exactitud final (época 60) | 0.7688 | **0.8830** |
| Diferencia | — | **+11.4 pp** |

**Discusión.** Con h=4 el hard mining **mejora** la exactitud en 11.4 puntos
porcentuales. Esto contrasta con el resultado con h=64 (donde el hard mining
empeoraba levemente al dataset estar ya saturado). Con h=4 en solo 60 épocas
el modelo aún no ha convergido uniformemente, y las muestras difíciles representan
puntos frontera que el modelo necesita ver más. El hard mining actúa como un
curricularizador implícito: fuerza al modelo a concentrarse en los ejemplos
más informativos antes de que el entrenamiento uniforme les dé suficiente atención.

Este resultado ilustra que el hard mining es útil cuando el modelo tiene capacidad
limitada y el entrenamiento aún no ha convergido.

---

### 5. Pruebas unitarias

`test_seleccion.py` — 8/8 pruebas pasaron:

- `quickselect` coincide con `np.sort(arr)[k]` para k ∈ {0, n/4, n/2, n−1}
- `mediana_quickselect` coincide con `np.median` para n par e impar
- `top_k_indices_heap` y `top_k_indices_sort` devuelven el mismo **conjunto** de índices
- Casos borde: n=1, k=1, array con el resultado conocido exacto

---

## Fase 3 — Estructuras de datos integradas al entrenamiento (RA3)

### 1. Descripción y justificación de cada estructura

#### 1.1 Cola de lotes — `ColaDeLotes` (deque)

`collections.deque` ofrece `append` y `popleft` en O(1) amortizado, lo que la
convierte en la estructura natural para una cola FIFO de mini-batches.

En cada época se llama a `cola.rellenar()`: baraja los índices con
`rng.permutation(n)` y deposita en la deque los slices de tamaño B. El loop de
entrenamiento saca lotes con `popleft()` en vez de usar el generador
`iterar_batches`. Las dos interfaces son intercambiables; la deque tiene la ventaja
de ser inspectable (se puede ver cuántos lotes quedan, reordenarlos, etc.) sin
coste adicional.

**Por qué no mejora el tiempo:** el generador también es O(1) por `yield`. Ambos
hacen exactamente el mismo trabajo aritmético (shuffling + slicing). La diferencia
observable es solo el overhead de Python por llamada, que es de milésimas de
milisegundo.

#### 1.2 Hash de pérdidas — `HashPerdidas` (dict)

Un `dict` Python actúa como tabla hash con acceso O(1) amortizado en lectura y
escritura. `HashPerdidas` mantiene `{índice_muestra: última_pérdida}` y se actualiza
dentro del bucle de mini-batches ya existente:

```
probs = red.forward(Xb)          # forward normal
red.sgd_step(red.backward(Yb), lr)
losses_batch = −Σ Yb·log(probs)  # reutiliza probs ya calculados
hash_p.actualizar(sel, losses_batch)
```

Al final de la época se hace `hash_p.perdidas_array()` (O(n)) para obtener el
vector de pérdidas y seleccionar las muestras difíciles.

**Comportamiento a h=4:** con 310 parámetros, un forward completo sobre los
1 438 ejemplos de entrenamiento es trivialmente rápido — el ahorro de no
hacer un forward extra es menor que el overhead de gestionar el dict Python
(ver sección 3.2).

#### 1.3 Poda por magnitud — quickselect Θ(N)

Para podar el p % de pesos de menor magnitud se necesita el umbral = el
⌊p·N⌋-ésimo valor más pequeño en `|W1|∪|W2|`. Con h=4, **N = 296 pesos** (W1:
64×4=256, W2: 4×10=40).

- **Con ordenamiento completo:** `np.sort(mags)[k]` → Θ(N log N) ≈ 296 × 8 ≈ 2 400 ops
- **Con quickselect:** `quickselect(mags, k-1)` → Θ(N) ≈ 296 ops

Tras encontrar el umbral, se zerean todos los pesos con `|w| ≤ umbral` con
una máscara vectorizada O(N).

---

### 2. Análisis de complejidad

| Operación | Estructura | Complejidad |
|---|---|---|
| Rellenar cola (1 época) | deque | Θ(n/B) appends = Θ(⌈n/B⌉) |
| Sacar un lote | deque | O(1) |
| Registrar pérdida de un batch | dict | O(B) |
| Consultar todas las pérdidas | dict | O(n) |
| Encontrar umbral de poda | quickselect | Θ(N) promedio |
| Aplicar máscara de poda | numpy | Θ(N) |

---

### 3. Experimentos empíricos

Todos los tiempos provienen de `resultados_fase3.csv` generado en esta máquina.
Modelo usado: **h=4**, B=32, 200 épocas.

---

#### 3.1 Cola vs generador — tiempo por época

![Cola vs generador](figuras/f3_cola_vs_gen.png)

| Método | Media (ms/época) |
|---|---|
| ColaDeLotes (deque) | **3.047** |
| Generador iterar\_batches | **3.055** |
| Diferencia | 0.007 ms |

**Discusión honesta.** La diferencia es de 0.007 ms sobre ~3 ms por época,
un 0.2 % completamente dentro del ruido de medición. Como predice el análisis
teórico, ambas implementaciones son O(1) por lote. La `deque` no introduce ni
elimina overhead medible para este tamaño de dataset. Su valor está en la
*flexibilidad* (inspección, reordenamiento), no en la velocidad.

---

#### 3.2 Hash vs recomputing — tiempo por época (hard mining, h=4)

![Hash vs recomputing](figuras/f3_hash_vs_recomp.png)

| Método | Media (ms/época) |
|---|---|
| Hash (sin forward extra) | **5.207** |
| Recomputing (forward extra) | **4.533** |
| Diferencia | −0.674 ms (hash es más lento) |

**Discusión honesta.** Con h=4 el resultado se invierte respecto a redes más
grandes: el hash es **14.9 % más lento** que hacer el forward extra. Esto ocurre
porque el modelo es tan pequeño (310 parámetros) que calcular `red.forward(X_train)`
sobre los 1 438 ejemplos cuesta ~0.2 ms — una operación trivial. Sin embargo,
gestionar el diccionario Python (1 438 inserciones + 1 438 lecturas por época)
introduce overhead de GC y hashing que supera ese coste. 

**Conclusión:** la estructura `HashPerdidas` es beneficiosa cuando el modelo
es lo suficientemente grande para que el forward extra sea costoso (h≥32 en este
dataset). Para modelos muy pequeños como h=4, el overhead de Python del dict
supera el ahorro teórico. La ventaja algorítmica persiste: el hash **evita** el
trabajo extra en principio; es la constante de implementación de Python la que
lo penaliza a esta escala.

---

#### 3.3 Poda — exactitud vs sparsity (h=4)

![Poda exactitud](figuras/f3_poda_exactitud.png)

| Sparsity | Pesos no nulos | Exactitud test |
|---|---|---|
| 0 % | 296 / 296 | 0.8579 |
| 10 % | 267 / 296 | 0.8607 |
| 20 % | 237 / 296 | 0.8607 |
| 30 % | 208 / 296 | 0.8607 |
| 40 % | 178 / 296 | 0.8524 |
| 50 % | 148 / 296 | 0.8329 |
| 60 % | 119 / 296 | 0.8106 |
| 70 % | 89 / 296 | 0.7604 |
| 80 % | 60 / 296 | 0.6657 |
| 90 % | 30 / 296 | 0.2925 |

**Discusión.** Con h=4 la red tiene solo 296 pesos, por lo que cada peso
importa más que en redes grandes. Aun así, el modelo mantiene su exactitud
(o la mejora levemente por efecto de regularización) hasta el 30 % de sparsity.
El colapso brusco al 90 % (solo 30 pesos sobrevivientes de 296) era esperable:
con tan pocos pesos la red pierde la capacidad de separar las 10 clases.

**Punto de operación recomendado:** 20–30 % de sparsity (reducción de ~70 pesos)
sin pérdida de exactitud.

---

#### 3.4 Poda — pesos no nulos vs sparsity

![Poda memoria](figuras/f3_poda_memoria.png)

La curva es lineal por construcción: `no_nulos = N·(1 − sparsity)` con N=296.
Confirma que `quickselect` produce exactamente el porcentaje solicitado.

---

### 4. Pruebas unitarias

`test_fase3.py` — **13/13 pruebas pasaron**.

---

## Fase 4 — Baselines y comparación final (RA4)

### 1. Baselines implementados

#### 1.1 k-NN (`knn.py`)

Clasificador de k vecinos más cercanos sin fase de entrenamiento (aprendiz perezoso).

**Distancia:** euclídea vectorizada con la identidad:

```
||a − b||² = ||a||² + ||b||² − 2·(a · bᵀ)
```

Se computa la matriz completa (n\_test × n\_train) con NumPy en una sola operación.

**Selección de vecinos:** reutiliza `top_k_indices_heap(-d, k)` de `seleccion.py`.
Negar las distancias convierte el problema de "k menores" en "k mayores", que
es exactamente lo que resuelve el heap de la Fase 2.

**Predicción:** voto por mayoría con `np.bincount`.

#### 1.2 Heapsort y Quicksort (`ordenamiento.py`)

| Algoritmo | Implementación | Complejidad |
|---|---|---|
| Heapsort | max-heap + sift\_down iterativo | Θ(n log n) siempre |
| Quicksort | Lomuto + pivote aleatorio + pila explícita | Θ(n log n) prom., O(n²) peor |

Ambos trabajan sobre listas Python y devuelven una nueva lista sin modificar el original.

---

### 2. Método Maestro para los ordenamientos

#### Quicksort — caso promedio

Con pivote aleatorio la partición parte el array por la mitad en promedio:

```
T(n) = 2·T(n/2) + Θ(n)
```

Parámetros: **a = 2**, **b = 2**, **f(n) = Θ(n)**.

```
n^{log_b a} = n^{log_2 2} = n^1 = n
```

Como f(n) = Θ(n) = Θ(n^{log_b a}), aplica el **Caso 2**:

$$\boxed{T(n) = \Theta(n \log n)}$$

**Peor caso** (pivote siempre en el extremo):
```
T(n) = T(n−1) + Θ(n)  →  Θ(n²)
```

El pivote aleatorio hace el peor caso improbable (probabilidad 2/n de elegir
el mínimo o máximo en cada paso).

#### Heapsort — todos los casos

- Construcción del max-heap (Floyd): Θ(n)
- Extracción de n elementos: cada `sift_down` es O(log n), ejecutado n veces → Θ(n log n)
- **Total: Θ(n log n) en todos los casos** — no hay peor caso cuadrático.

---

### 3. Experimentos empíricos

Todos los datos provienen de `resultados_fase4.csv` generado en esta máquina.

---

#### 3.1 k-NN: exactitud y tiempo de predicción vs k

![k-NN vs k](figuras/f4_knn_vs_k.png)

| k | Exactitud test | Tiempo predict (s) |
|---|---|---|
| 1 | **0.9861** | 0.143 |
| 3 | **0.9861** | 0.198 |
| 5 | **0.9861** | 0.199 |
| 7 | 0.9833 | 0.237 |

k=1, 3 y 5 alcanzan la misma exactitud máxima (98.61 %). k=7 baja ligeramente
porque con más vecinos el voto se diluye en las zonas de frontera entre clases.

---

#### 3.2 Ordenamiento: heapsort vs quicksort vs np.sort

![Sorts vs n](figuras/f4_sorts_vs_n.png)

| n | Heapsort (ms) | Quicksort (ms) | np.sort (ms) | ratio heap/np |
|---|---|---|---|---|
| 100 | 0.13 | 0.10 | 0.002 | 65× |
| 500 | 0.98 | 0.67 | 0.004 | 245× |
| 1 000 | 2.24 | 1.50 | 0.007 | 320× |
| 2 000 | 5.15 | 3.22 | 0.036 | 143× |
| 5 000 | 14.33 | 9.19 | 0.069 | 208× |

**Discusión.** Las tres curvas muestran la forma correcta para Θ(n log n).
Quicksort es ~35 % más rápido que heapsort en Python puro (mejor localidad de
caché). `np.sort` supera a ambos por 140–320× gracias a la implementación C
optimizada — el mismo patrón observado en Fase 2. La lección se repite: la brecha
Python vs C domina sobre la complejidad asintótica a escalas moderadas.

---

#### 3.3 Comparación final: MLP (h=4) vs k-NN

![Comparación final](figuras/f4_comparacion_final.png)

| Modelo | Exactitud test | Tiempo entrenamiento | Tiempo predicción | Memoria |
|---|---|---|---|---|
| **MLP (h=4, E=200)** | **0.8579** | 0.610 s | **0.13 ms** | **2.4 KB** (310 params) |
| k-NN (k=1) | **0.9861** | **0 s** | 141 ms | 730.2 KB |
| Ventaja MLP | — | — | **1 085× más rápido** | **304× menos memoria** |
| Ventaja k-NN | **+13.8 pp exactitud** | **sin entrenamiento** | — | — |

**Discusión honesta.**

k-NN con k=1 supera al MLP h=4 por **13.8 puntos porcentuales** (98.61 % vs 85.79 %).
Este resultado es esperado y ya fue explicado en la sección 6.1: k-NN accede a toda
la potencia del dataset y es no paramétrico, mientras que el MLP h=4 tiene solo
310 parámetros y una **capacidad estructuralmente limitada**. No es un problema
de optimización (el protocolo de la sección 9 confirma que 10 000 épocas no mejoran
sobre 200), sino de representación.

Las diferencias estructurales en favor del MLP son muy grandes:

- **Predicción:** el MLP hace 2 multiplicaciones matriciales pequeñas (forward de
  310 parámetros) en 0.13 ms para 359 muestras. k-NN necesita calcular 359×1 438 =
  516 K distancias y 359 búsquedas en heap — tarda 141 ms, **1 085× más lento**.
- **Memoria:** el MLP almacena 310 parámetros (2.4 KB). k-NN almacena todo el
  conjunto de entrenamiento: 1 438×64 floats ≈ 730 KB, **304× más**. En datasets
  grandes (millones de muestras), k-NN es inviable mientras que el MLP predice
  en tiempo constante.
- **Generalización:** el MLP aprende una función paramétrica compacta; k-NN es
  un estimador no paramétrico que no comprime el conocimiento.

La elección h=4 fue forzada por el protocolo (mínimo que supera 85 %). Si el
criterio fuera maximizar exactitud, h=64 alcanzaría el 98.3 % igualando a k-NN.

---

### 4. Pruebas unitarias

`test_fase4.py` — **15/15 pruebas pasaron**.

---

## Sección 9 — Protocolo del profesor (`protocolo.py`)

### Descripción

El protocolo evalúa el modelo h=4 en tres escenarios para caracterizar su
comportamiento con respecto a la meta del 85 %, las técnicas de las fases
anteriores y el límite de capacidad.

---

### Paso 1: Entrenamiento base — h=2 vs h=4 (200 épocas)

| h | Exactitud test | Supera 85 % |
|---|---|---|
| 2 | 0.7103 | No |
| **4** | **0.8579** | **Sí** |

h=2 (160 parámetros) no puede representar las 10 clases de dígitos con
suficiente precisión: techo en ~71 %. h=4 (310 parámetros) es el mínimo que
cruza el umbral, confirmando la selección del experimento 6.1.

---

### Paso 2: Algoritmos sobre el modelo h=4

**Hard mining (60 épocas):**

| Método | Exactitud test |
|---|---|
| Uniforme | 0.7688 |
| Hard mining (top 20 %) | **0.8830** |
| Mejora | **+11.4 pp** |

Con h=4 en 60 épocas el modelo aún está convergiendo; el hard mining acelera
la convergencia dirigiendo el gradiente hacia los ejemplos más informativos.

**Poda por magnitud (sobre red entrenada 200 épocas):**

| Sparsity | Pesos restantes | Exactitud test |
|---|---|---|
| 0 % | 296 | 0.8579 |
| 30 % | 208 | 0.8607 |
| 50 % | 148 | 0.8329 |
| 90 % | 30 | 0.2925 |

La red es robusta hasta el 30 % de sparsity sin pérdida de exactitud.
El colapso al 90 % refleja el límite natural de una red de solo 296 pesos.

---

### Paso 3: Límite de capacidad — 5 corridas × 10 000 épocas

| Configuración | Exactitud media | Desviación |
|---|---|---|
| 200 épocas (referencia) | 0.8579 | — |
| 10 000 épocas (5 semillas 0–4) | **0.8535** | **±0.0231** |
| Delta | −0.0045 | — |

![Protocolo convergencia](figuras/protocolo_convergencia.png)

**Resultado honesto.** Entrenar 50 veces más épocas (10 000 vs 200) **no mejora**
la exactitud media — incluso la baja marginalmente (−0.0045). Esto es la evidencia
directa de que la brecha entre h=4 (85.8 %) y k-NN (98.6 %) es un **límite de
capacidad**, no de optimización. Con solo 296 pesos, el modelo ya ha aprendido todo
lo que puede representar; más épocas solo añaden varianza entre semillas (±2.31 pp).

La conclusión metodológica es importante: **cuando la exactitud se estanca antes
de converger al objetivo, la solución correcta es aumentar h, no añadir épocas**.

---

## Conclusión del proyecto

El proyecto construyó una cadena completa desde los cimientos matemáticos hasta
los baselines de comparación, integrando estructuras de datos y algoritmos en
cada fase. El hilo conductor es el **modelo h=4**: el mínimo que supera el criterio
del 85 %, con 310 parámetros y complejidad espacial Θ(h·(d+k)).

| Fase | Módulos | Resultado clave |
|---|---|---|
| **1 — MLP** | mlp.py, data.py, train.py, gradient\_check.py | Backprop verificado (error ≤ 1.34×10⁻⁸). h=4 elegido como mínimo que supera 85 % (85.79 %). |
| **2 — Selección** | seleccion.py, train\_hardmining.py | Quickselect Θ(n). Hard mining: +11.4 pp con h=4 en 60 épocas (modelo aún convergiendo). |
| **3 — Estructuras** | cola\_lotes.py, hash\_perdidas.py, poda.py | deque: sin ganancia de tiempo (ambas O(1)). Hash: overhead de Python supera el ahorro a h=4. Poda: 30 % de sparsity sin pérdida. |
| **4 — Baselines** | knn.py, ordenamiento.py | k-NN supera al MLP h=4 en exactitud (+13.8 pp) pero es 1 085× más lento en predicción y usa 304× más memoria. La diferencia es de capacidad, no de optimización. |
| **9 — Protocolo** | protocolo.py | 10 000 épocas no mejoran sobre 200 (−0.0045): límite de capacidad confirmado. Hard mining y poda funcionan sobre h=4. |

**Resultado transversal:** la brecha entre complejidad asintótica e implementación
real (Python vs C/NumPy) es el hilo conductor de las Fases 2, 3 y 4. Los
algoritmos correctos en Python puro siempre son más lentos que las versiones C
optimizadas, pero muestran la pendiente teórica correcta al variar n, lo que
valida la teoría y enseña cuándo la constante de implementación importa más que
el exponente.
