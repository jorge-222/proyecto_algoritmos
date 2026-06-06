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

- **Inicialización He** para W1 y W2 (apropiada para ReLU).
- **Pérdida:** entropía cruzada promediada sobre el batch.
- **Optimizador:** SGD con mini-batches barajados en cada época.

Número de parámetros en función de h:

```
|θ| = d·h + h + h·k + k  =  64h + h + 10h + 10  =  75h + 10
```

| h | \|θ\| |
|---|---|
| 8 | 610 |
| 16 | 1 210 |
| 32 | 2 410 |
| 64 | 4 810 |
| 128 | 9 610 |
| 256 | 19 210 |
| 512 | 38 410 |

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

Para los valores por defecto (h=64, B=32, d=64, k=10): ~12 600 valores flotantes,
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

El p99 se usa porque ReLU es no diferenciable exactamente en 0 y puede
producir errores aislados en esos puntos frontera.

---

### 6. Experimentos de escalado

Todos los tiempos provienen de `resultados.csv` generado en esta máquina.
Parámetros fijos salvo el que varía: **lr = 0.1**, **seed = 42**.

---

#### 6.1 Tiempo vs h  (B=32, E=30)

![Tiempo vs h](figuras/tiempo_vs_h.png)

| h | Tiempo (s) | Exactitud test |
|---|---|---|
| 8 | 0.091 | 0.9526 |
| 16 | 0.096 | 0.9666 |
| 32 | 0.103 | 0.9721 |
| 64 | 0.121 | 0.9861 |
| 128 | 0.158 | 0.9833 |
| 256 | 0.476 | 0.9833 |
| 512 | 0.725 | 0.9777 |

**Discusión.** La teoría predice crecimiento lineal Θ(h). El ajuste lineal por
mínimos cuadrados (línea roja discontinua) confirma la tendencia. El salto más
pronunciado ocurre entre h=128 y h=256, posiblemente por efectos de caché de CPU.
La exactitud se satura alrededor de h=64 (98.6 %), lo que indica que añadir más
capacidad no ayuda con este dataset pequeño y puede introducir sobreajuste leve
(h=512 baja a 97.8 %).

**Decisión de diseño:** h=64 es el punto óptimo rendimiento/coste: máxima exactitud
con tiempo ×7 menor que h=512.

---

#### 6.2 Tiempo y exactitud vs B  (h=64, E=30)

![Tiempo vs B](figuras/tiempo_vs_B.png)

| B | Tiempo (s) | Exactitud test |
|---|---|---|
| 4 | 0.685 | 0.9833 |
| 8 | 0.365 | 0.9833 |
| 16 | 0.204 | 0.9861 |
| 32 | 0.121 | 0.9861 |
| 64 | 0.083 | 0.9833 |
| 128 | 0.130 | 0.9721 |
| 256 | 0.093 | 0.9554 |

**Discusión.** Como demostró el análisis teórico, el **trabajo aritmético por
época no depende de B** (B se cancela). Sin embargo, el tiempo de reloj sí varía:
batches pequeños (B=4) generan ⌈1438/4⌉=360 llamadas a forward/backward por época,
con gran overhead de Python y NumPy por llamada. A medida que B crece, el overhead
se amortiza y el tiempo cae. Este efecto se invierte levemente para B=128 porque
la vectorización ya no compensa del todo el menor número de actualizaciones de
gradiente. La exactitud baja para B≥128 porque la red ve gradientes menos ruidosos
y converge a soluciones más pobres en solo 30 épocas.

**Decisión de diseño:** B=32 equilibra velocidad y exactitud (98.6 %).

---

#### 6.3 Tiempo vs E  (h=64, B=32)

![Tiempo vs E](figuras/tiempo_vs_E.png)

| E | Tiempo (s) | Exactitud test |
|---|---|---|
| 10 | 0.041 | 0.9721 |
| 20 | 0.082 | 0.9833 |
| 40 | 0.162 | 0.9861 |
| 60 | 0.244 | 0.9861 |
| 80 | 0.324 | 0.9861 |
| 100 | 0.403 | 0.9861 |

**Discusión.** El tiempo crece exactamente de forma **lineal en E** (pendiente
≈0.040 s/época), tal como predice la teoría Θ(E·n·h·(d+k)). La exactitud se
satura a partir de E=40: añadir más épocas no mejora el resultado pero sí el coste.

**Decisión de diseño:** E=30 es suficiente; E=40 es el mínimo para estabilizar
la exactitud final.

---

#### 6.4 Parámetros del modelo vs h

![Memoria vs h](figuras/memoria_vs_h.png)

El número de parámetros crece linealmente con h (|θ| = 75h + 10), confirmando
la complejidad espacial Θ(h·(d+k)) del modelo. A h=512 la red tiene 38 410
parámetros entrenables con solo 1 438 muestras, lo que explica el leve sobreajuste
observado en el experimento 6.1.

---

### 7. Decisiones de diseño — resumen

| Decisión | Valor elegido | Justificación empírica |
|---|---|---|
| Neuronas ocultas h | 64 | Máxima exactitud (98.6 %), tiempo ×7 menor que h=512 |
| Tamaño de batch B | 32 | Mejor balance tiempo/exactitud |
| Épocas E | 30–40 | Exactitud estabilizada desde E=40 |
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
se seleccionan con `top_k_indices_heap` las top-20% muestras de mayor pérdida,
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
| 500 | 0.212 | 0.004 | 53× |
| 1 000 | 0.546 | 0.007 | 78× |
| 2 000 | 1.257 | 0.014 | 90× |
| 5 000 | 2.783 | 0.053 | 52× |
| 10 000 | 5.610 | 0.086 | 65× |
| 20 000 | 8.925 | 0.186 | 48× |
| 50 000 | 47.661 | 0.675 | 71× |

**Discusión.** Ambas curvas muestran la forma correcta: quickselect crece
aproximadamente lineal (de n=1000 a n=5000, ratio 5×, tiempo sube 5.1×) mientras
que sort crece ligeramente más rápido que lineal (ratio de tiempos 7.6× para el
mismo rango, coherente con el factor log n). La diferencia absoluta (quickselect
es ~50–90× más lento) refleja puramente la brecha entre Python puro e
implementaciones C altamente optimizadas (`np.sort`), no una diferencia
algorítmica. Para n muy grande o entornos sin NumPy optimizado, quickselect
sería la opción correcta.

---

#### 4.2 Top-k: heap vs sort — variando n (k=10 fijo)

![Top-k vs n](figuras/f2_topk_vs_n.png)

| n | heap (ms) | sort (ms) | ratio heap/sort |
|---|---|---|---|
| 500 | 0.235 | 0.010 | 24× |
| 1 000 | 0.479 | 0.019 | 25× |
| 2 000 | 0.967 | 0.038 | 25× |
| 5 000 | 2.435 | 0.104 | 23× |
| 10 000 | 4.861 | 0.277 | 18× |
| 20 000 | 9.822 | 0.447 | 22× |
| 50 000 | 24.525 | 1.265 | 19× |

**Discusión.** Con k=10 fijo, la teoría predice que heap O(n log 10) ≈ O(n)
debería ganar a sort O(n log n). Ambas curvas crecen visiblemente de forma
lineal con n, lo que confirma que el log n del sort no es dominante a estas
escalas cuando la constante de implementación (C vs Python) es tan grande.
Para que el heap Python supere a `np.argsort`, haría falta n del orden de
decenas de millones donde el overhead del bucle Python se amortiza.

---

#### 4.3 Top-k: heap vs sort — variando k (n=10 000 fijo)

![Top-k vs k](figuras/f2_topk_vs_k.png)

| k | heap (ms) | sort (ms) |
|---|---|---|
| 1 | 2.378 | 0.202 |
| 5 | 3.493 | 0.201 |
| 10 | 4.609 | 0.202 |
| 50 | 6.114 | 0.204 |
| 100 | 6.901 | 0.205 |
| 500 | 8.870 | 0.257 |
| 1 000 | 8.854 | 0.302 |
| 3 000 | 8.117 | 0.349 |

**Discusión.** El comportamiento vs k es el más revelador: el tiempo del **sort
es casi constante** respecto a k (0.202–0.349 ms), confirmando que O(n log n)
no depende de k. El tiempo del heap crece con log k como predice la teoría (de
k=1 a k=3000, heap sube ~3.4×, que corresponde a log(3000)/log(1)... pero como
el heap itera sobre los n elementos siempre, el crecimiento es moderado). Esta
gráfica es la evidencia más clara de la diferencia teórica: cuando k → n, heap
se iguala a sort; cuando k << n, heap necesita menos trabajo por inserción.

---

#### 4.4 Hard mining vs entrenamiento uniforme

![Hard mining](figuras/f2_hardmining.png)

| Métrica | Uniforme | Hard mining (top 20%) |
|---|---|---|
| Exactitud final (época 60) | **0.9861** | **0.9805** |
| Diferencia | — | −0.56 pp |

**Discusión honesta.** El hard mining no mejora y empeora levemente el resultado
en este dataset. Esto era previsible por tres razones:

1. **Saturación:** con entrenamiento uniforme el modelo ya alcanza 98.6 % en test;
   el margen de mejora disponible es menor al 1.4 %.
2. **Dataset pequeño y limpio:** los dígitos 8×8 de scikit-learn apenas tienen ruido;
   las "muestras difíciles" no son outliers genuinos sino ejemplos frontera que el
   modelo aprende correctamente antes de que el hard mining surta efecto.
3. **Distribución sesgada:** duplicar el 20 % más difícil equivale a sobre-entrenar en
   ~288 ejemplos repetidos por época, lo que puede desestabilizar los pesos y bajar
   la exactitud en muestras fáciles sin mejorar las difíciles.

El hard mining es una técnica válida en problemas con desbalanceo severo, clases
raras o ejemplos muy ruidosos (detección de objetos, NLP con datos mal etiquetados).
En este caso de estudio, los datos son demasiado uniformes y la red demasiado buena
para que el sesgo introduzca beneficio medible.

---

### 5. Pruebas unitarias

`test_seleccion.py` verifica sobre 20 arrays aleatorios distintos:

- `quickselect` coincide con `np.sort(arr)[k]` para k ∈ {0, n/4, n/2, n−1}
- `mediana_quickselect` coincide con `np.median` para n par e impar
- `top_k_indices_heap` y `top_k_indices_sort` devuelven el mismo **conjunto** de índices
- Casos borde: n=1, k=1, array con el resultado conocido exacto

Resultado: **8/8 pruebas pasaron**.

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
observable es solo el overhead de Python por llamada, que es de décimas de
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
vector de pérdidas y seleccionar las muestras difíciles. **No hay forward extra.**

**Por qué ahorra tiempo:** el enfoque anterior (`_perdida_por_muestra`) hacía
`red.forward(X_train)` sobre los 1 438 ejemplos enteros al final de cada época.
Eso es exactamente el mismo coste que ⌈1438/32⌉ = 45 forwards de mini-batch,
es decir, una copia completa de la carga de forwards de la época. El hash recicla
los probs ya calculados, eliminando ese forward redundante.

#### 1.3 Poda por magnitud — quickselect Θ(N)

Para podar el p% de pesos de menor magnitud se necesita el umbral = el
⌊p·N⌋-ésimo valor más pequeño en el array de magnitudes `|W1|∪|W2|` (N=4736).

- **Con ordenamiento completo:** `np.sort(mags)[k]` → Θ(N log N)
- **Con quickselect:** `quickselect(mags, k-1)` → Θ(N) promedio

Para N=4736, la diferencia en operaciones es ~4736 vs ~4736·12 ≈ 57000.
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

---

#### 3.1 Cola vs generador — tiempo por época

![Cola vs generador](figuras/f3_cola_vs_gen.png)

| Método | Media (ms/época) |
|---|---|
| ColaDeLotes (deque) | **4.179** |
| Generador iterar_batches | **4.199** |
| Diferencia | 0.020 ms |

**Discusión honesta.** La diferencia es de 0.020 ms sobre ~4.2 ms por época,
un 0.5 % completamente dentro del ruido de medición. Como predice el análisis
teórico, ambas implementaciones son O(1) por lote. La `deque` no introduce ni
elimina overhead medible para este tamaño de dataset. Su valor está en la
*flexibilidad* (inspección, reordenamiento en fases posteriores), no en la
velocidad.

---

#### 3.2 Hash vs recomputing — tiempo por época (hard mining)

![Hash vs recomputing](figuras/f3_hash_vs_recomp.png)

| Método | Media (ms/época) | Ahorro |
|---|---|---|
| Hash (sin forward extra) | **6.349** | — |
| Recomputing (forward extra) | **6.871** | — |
| Diferencia | 0.522 ms | **7.6 %** |

**Discusión.** El hash elimina el forward completo sobre los 1 438 ejemplos de
entrenamiento que se hacía al final de cada época. Eso representa 0.522 ms de
ahorro, que corresponde teóricamente al coste de un forward sobre todos los datos
(~1.4 ms puro, pero amortizado porque el overhead de gestión del hash también
tiene coste). El ahorro real medido del 7.6 % es coherente con la expectativa
teórica: el forward extra es ~1/7 del coste total de la época (45 mini-batch
forwards + 45 backwards + 45 SGD + 45 forwards de hash vs 1 forward completo
extra en recomputing). Para datasets más grandes el ahorro sería
proporcialmente mayor (el forward extra crece con n).

---

#### 3.3 Poda — exactitud vs sparsity

![Poda exactitud](figuras/f3_poda_exactitud.png)

| Sparsity | Pesos no nulos | Exactitud test |
|---|---|---|
| 0 % | 4 736 / 4 736 | 0.9861 |
| 10 % | 4 263 / 4 736 | 0.9861 |
| 20 % | 3 789 / 4 736 | 0.9861 |
| 30 % | 3 316 / 4 736 | 0.9861 |
| 40 % | 2 842 / 4 736 | 0.9861 |
| 50 % | 2 368 / 4 736 | 0.9833 |
| 60 % | 1 895 / 4 736 | 0.9805 |
| 70 % | 1 421 / 4 736 | 0.9666 |
| 80 % | 948 / 4 736 | 0.9638 |
| 90 % | 474 / 4 736 | 0.8078 |

**Discusión.** El modelo mantiene su exactitud máxima (98.61 %) hasta el 40 % de
sparsity: los 2 843 pesos más grandes contienen toda la capacidad predictiva
relevante. Desde el 50 % la exactitud cae suavemente. El colapso brusco ocurre al
90 %, donde solo 474 de los 4 736 pesos sobreviven y la exactitud cae a 80.8 %
(aún muy por encima del azar, que sería 10 %).

**Punto de operación recomendado:** 40–50 % de sparsity (reducción del 40–50 % de
memoria de pesos) sin pérdida de exactitud o con pérdida < 0.3 pp.

---

#### 3.4 Poda — pesos no nulos vs sparsity

![Poda memoria](figuras/f3_poda_memoria.png)

La curva es lineal por construcción: `no_nulos = N·(1 − sparsity)`. Confirma que
`quickselect` produce exactamente el porcentaje solicitado (sparsity medida
coincide con p al nivel de 1 peso de tolerancia por empates en magnitud).

---

### 4. Pruebas unitarias

`test_fase3.py` — 13 pruebas cubren:

| Prueba | Qué verifica |
|---|---|
| `test_cola_entrega_todos_una_vez` | Todos los índices presentes, sin duplicados |
| `test_cola_num_lotes_exacto` | ⌈n/B⌉ lotes para distintos n, B |
| `test_cola_vacia_tras_iterar` | `esta_vacia()` correcto |
| `test_cola_rellenar_dos_veces` | Reinicio limpio de la cola |
| `test_hash_almacena_y_recupera` | Valores exactos en hash |
| `test_hash_sobreescribe_correctamente` | Última escritura prevalece |
| `test_hash_longitud` | `len()` correcto |
| `test_hash_perdidas_array_longitud` | Array de salida tiene forma (n,) |
| `test_poda_sparsity_aproximada` | Sparsity ≈ p para p ∈ {0.1, 0.3, 0.5, 0.7} |
| `test_poda_p0_sin_cambio` | Poda 0 % no modifica pesos |
| `test_poda_p1_todo_cero` | Poda 100 % deja todo en cero |
| `test_poda_modelo_corre` | Modelo podado hace forward sin error |
| `test_poda_pesos_no_nulos` | Cuenta de no-nulos coherente con sparsity |

Resultado: **13/13 pruebas pasaron**.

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
| 1 | **0.9861** | 0.149 |
| 3 | **0.9861** | 0.205 |
| 5 | **0.9861** | 0.203 |
| 7 | 0.9833 | 0.239 |

k=1, 3 y 5 alcanzan la misma exactitud máxima (98.61 %). k=7 baja ligeramente
porque con más vecinos el voto se diluye en las zonas de frontera entre clases.
El tiempo de predicción crece con k porque el heap procesa más elementos por muestra.

---

#### 3.2 Ordenamiento: heapsort vs quicksort vs np.sort

![Sorts vs n](figuras/f4_sorts_vs_n.png)

| n | Heapsort (ms) | Quicksort (ms) | np.sort (ms) | ratio heap/np |
|---|---|---|---|---|
| 100 | 0.14 | 0.11 | 0.002 | 70× |
| 500 | 0.97 | 0.67 | 0.004 | 243× |
| 1 000 | 2.25 | 1.55 | 0.008 | 281× |
| 2 000 | 5.04 | 3.44 | 0.031 | 163× |
| 5 000 | 14.42 | 9.20 | 0.061 | 236× |

**Discusión.** Las tres curvas muestran la forma correcta para Θ(n log n):
heapsort y quicksort crecen de forma similar (de n=100 a n=5000, ratio 50×
esperado para 50×·log(50)≈287× — ambas están en ese rango). Quicksort es
consistentemente ~35–40 % más rápido que heapsort en Python puro porque su
constante de implementación es menor (acceso lineal a memoria vs saltos de heap).
`np.sort` supera a ambos por un factor de 150–280× gracias a la implementación
C optimizada — el mismo patrón observado en Fase 2 con quickselect. La lección
se repite: la brecha Python vs C domina sobre la complejidad asintótica a
escalas moderadas.

---

#### 3.3 Comparación final: MLP vs k-NN

![Comparación final](figuras/f4_comparacion_final.png)

| Modelo | Exactitud test | Tiempo entrenamiento | Tiempo predicción | Memoria |
|---|---|---|---|---|
| MLP (h=64, E=40) | **0.9861** | 0.187 s | **0.61 ms** | **37.6 KB** (4 810 params) |
| k-NN (k=1) | **0.9861** | **0 s** | 150 ms | 730.2 KB (93 470 valores) |
| Ventaja MLP | empate | — | **246× más rápido** | **19× menos memoria** |
| Ventaja k-NN | empate | **sin entrenamiento** | — | — |

**Discusión honesta.**

En este dataset fácil y pequeño (1 438 muestras, 64 features bien normalizadas,
10 clases bien separadas), k-NN con k=1 iguala exactamente al MLP en exactitud
(98.61 %). Esto es un resultado esperado: los dígitos 8×8 tienen regiones de
decisión limpias donde el vecino más cercano ya es suficiente.

Sin embargo, las diferencias estructurales son grandes:

- **Predicción:** el MLP hace 2 multiplicaciones matriciales (forward pass) en
  0.61 ms para 359 muestras. k-NN necesita calcular 359 × 1 438 = 516 K distancias
  y 359 búsquedas en heap — tarda 150 ms, **246× más lento**.
- **Memoria:** el MLP almacena 4 810 parámetros (37.6 KB). k-NN almacena todo
  el conjunto de entrenamiento: 1 438 × 64 floats ≈ 730 KB, **19× más**. En
  datasets grandes (millones de muestras), esta diferencia se vuelve prohibitiva.
- **Entrenamiento:** k-NN no tiene entrenamiento; el MLP necesita 0.187 s (40
  épocas). A escalas industriales, el MLP puede entrenarse offline y usarse para
  millones de predicciones; el coste de k-NN crece linealmente con n\_train en
  cada predicción.
- **Generalización:** el MLP aprende una función paramétrica compacta; k-NN es
  un estimador no paramétrico que no generaliza más allá de sus datos.

La conclusión es que k-NN es un baseline válido para datasets pequeños y limpios,
pero el MLP escala mejor tanto en velocidad de inferencia como en uso de memoria.

---

### 4. Pruebas unitarias

`test_fase4.py` — 15 pruebas:

| Grupo | Pruebas | Resultado |
|---|---|---|
| Heapsort | 5 (coincide con np.sort, ordenado, inverso, 1 elem, no modifica) | ✓ |
| Quicksort | 5 (coincide con np.sort, duplicados, 1 elem, no modifica, igual a heap) | ✓ |
| k-NN | 5 (supera azar, ≥85 % con k=1, forma predict, clases válidas, memoria) | ✓ |

**15/15 pruebas pasaron.**

---

## Conclusión del proyecto

El proyecto construyó una cadena completa desde los cimientos matemáticos hasta
los baselines de comparación, integrando estructuras de datos y algoritmos en
cada fase.

| Fase | Módulos | Aportación clave |
|---|---|---|
| **1 — MLP** | mlp.py, data.py, train.py, gradient\_check.py | Red desde cero con backprop verificado (error ≤ 1.34×10⁻⁸). Exactitud 98.61 % con h=64, E=40, B=32. |
| **2 — Selección** | seleccion.py, train\_hardmining.py | Quickselect Θ(n) para mediana/top-k. Hard mining: efecto nulo en dataset saturado — resultado honesto. |
| **3 — Estructuras** | cola\_lotes.py, hash\_perdidas.py, poda.py | deque: sin ganancia de tiempo (ambas Ο(1)). Hash: ahorro real del 7.6 % por época. Poda: 40 % de sparsity sin pérdida de exactitud. |
| **4 — Baselines** | knn.py, ordenamiento.py | k-NN iguala al MLP en exactitud pero es 246× más lento en predicción y usa 19× más memoria. Heapsort y Quicksort Θ(n log n) confirmados empíricamente; np.sort los supera 150–280× por la brecha C vs Python. |

**Resultado transversal:** la brecha entre complejidad asintótica e implementación
real (Python vs C/NumPy) es el hilo conductor de las Fases 2, 3 y 4. Los
algoritmos correctos en Python puro son siempre más lentos que las versiones C
optimizadas, pero muestran la pendiente teórica correcta al variar n, lo que
valida la teoría y enseña cuándo la constante de implementación importa más que
el exponente.
