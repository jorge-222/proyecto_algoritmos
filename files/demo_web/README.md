# Demo Web — MLP de Dígitos 8×8

Interfaz Flask que entrena el MLP desde cero y muestra el progreso en tiempo real.

## Instalación

```bash
pip install flask
```

## Ejecutar

Desde la **raíz del proyecto** (`proyecto_algoritmos/`):

```bash
python files/demo_web/app.py
```

Luego abrir **http://localhost:5000** en el navegador.

## Qué muestra

- Configuración del dataset y la arquitectura (64 → h ReLU → 10 Softmax)
- Sliders para ajustar épocas, neuronas ocultas, learning rate y mini-lote
- Barra de progreso y gráfica de exactitud en TEST en tiempo real
- Exactitud final en test (~98 %) y error del chequeo de gradiente (~1e-8)

## Notas

- Solo requiere `flask`; el núcleo del proyecto sigue dependiendo solo de `numpy` y `scikit-learn`.
- El entrenamiento corre en el hilo de la petición HTTP; no abrir dos pestañas a la vez.
