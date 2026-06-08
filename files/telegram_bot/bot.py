"""
Bot de Telegram para clasificar digitos con el MLP entrenado desde cero.
Demuestra todas las fases del proyecto (MLP, seleccion, ordenamiento, estructuras, kNN).

Arranca con:
    TELEGRAM_TOKEN=<token> python bot.py
"""

import os
import sys
import io
import copy
import time
import logging
import random
from pathlib import Path

import numpy as np
from PIL import Image
from telegram import Update
from telegram.ext import (
    Application,
    CommandHandler,
    MessageHandler,
    ContextTypes,
    filters,
)

# --------------------------------------------------------------------------- #
# Rutas
# --------------------------------------------------------------------------- #
_HERE  = Path(__file__).resolve().parent
_FILES = _HERE.parent
_FIGS  = _FILES.parent / "figuras"

if str(_FILES) not in sys.path:
    sys.path.insert(0, str(_FILES))

from mlp import MLP
from data import cargar_datos, one_hot
from gradient_check import chequeo_gradiente

# --------------------------------------------------------------------------- #
# Logging
# --------------------------------------------------------------------------- #
logging.basicConfig(
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger(__name__)

# --------------------------------------------------------------------------- #
# Estado global
# --------------------------------------------------------------------------- #
estado = {
    "red":      None,
    "exactitud": None,
    "mean":     None,
    "std":      None,
    "X_train":  None,
    "y_train":  None,
    "X_test":   None,
    "y_test":   None,
}


# --------------------------------------------------------------------------- #
# Utilidades
# --------------------------------------------------------------------------- #
def _entrenar_modelo(verbose=False):
    """Entrena con la config del informe: h=4, lr=0.10, 200 epocas, B=32."""
    from train import iterar_batches, exactitud

    X_train, y_train, X_test, y_test, mean, std = cargar_datos(seed=42)
    Y_train = one_hot(y_train, 10)

    red = MLP(n_input=64, n_hidden=4, n_output=10, seed=42)
    rng = np.random.default_rng(42)

    for _ in range(200):
        for Xb, Yb in iterar_batches(X_train, Y_train, 32, rng):
            red.forward(Xb)
            grads = red.backward(Yb)
            red.sgd_step(grads, lr=0.10)

    acc = exactitud(red, X_test, y_test)

    estado.update(
        red=red, exactitud=acc, mean=mean, std=std,
        X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
    )
    if verbose:
        logger.info("Entrenamiento completado. Exactitud test: %.4f", acc)
    return red, acc


def _enviar_figura(nombre: str):
    """Devuelve (open_file, True) o (None, False) si no existe la figura."""
    p = _FIGS / nombre
    if p.exists():
        return open(p, "rb"), True
    return None, False


# --------------------------------------------------------------------------- #
# Comandos existentes
# --------------------------------------------------------------------------- #
async def cmd_start(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    texto = (
        "*Bot clasificador de digitos* (MLP 64->4->10)\n\n"
        "Implementado desde cero con NumPy sobre digitos 8x8 de scikit-learn.\n\n"
        "*Comandos basicos:*\n"
        "  /start /help  -- esta ayuda\n"
        "  /info         -- arquitectura y exactitud en test\n"
        "  /entrenar     -- reentrena la red\n"
        "  /clasificar   -- clasifica imagen aleatoria del test\n\n"
        "*Fases del proyecto:*\n"
        "  /complejidad  -- coste teorico del entrenamiento\n"
        "  /quickselect  -- mediana en O(n) con Quickselect\n"
        "  /topk         -- top-k con heap vs sort\n"
        "  /ordenamiento -- Heapsort vs Quicksort vs np.sort\n"
        "  /estructuras  -- cola de lotes, hash de perdidas y poda\n"
        "  /knn          -- MLP vs k-NN: exactitud, tiempo y memoria\n\n"
        "Tambien puedes *enviar una foto* de un digito para clasificarla."
    )
    await update.message.reply_text(texto, parse_mode="Markdown")


async def cmd_help(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    texto = (
        "*Ayuda del bot*\n\n"
        "MLP entrenado *desde cero con NumPy* sobre digitos 8x8 "
        "(1797 imagenes, 10 clases).\n\n"
        "*Comandos basicos:*\n"
        "  /info         -- arquitectura y exactitud en test\n"
        "  /entrenar     -- reentrena + chequeo de gradiente\n"
        "  /clasificar   -- imagen aleatoria del test\n\n"
        "*Algoritmos y analisis (fases del proyecto):*\n"
        "  /complejidad  -- derivacion Theta(E*n*h*(d+k)) y grafica\n"
        "  /quickselect  -- Quickselect O(n) vs np.median\n"
        "  /topk         -- heap O(n log k) vs sort O(n log n)\n"
        "  /ordenamiento -- Heapsort / Quicksort / np.sort\n"
        "  /estructuras  -- ColaDeLotes, HashPerdidas y poda\n"
        "  /knn          -- comparacion MLP vs k-NN\n\n"
        "*Fotos:*  envia una imagen de un digito y el bot la clasifica.\n\n"
        "Advertencia: el modelo se entreno con imagenes 8x8 sinteticas. "
        "Con fotos reales la exactitud es limitada por diferencia de dominio."
    )
    await update.message.reply_text(texto, parse_mode="Markdown")


async def cmd_info(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    acc = estado["exactitud"]
    acc_str = f"{acc:.4f} ({acc * 100:.1f} %)" if acc is not None else "desconocida"
    texto = (
        "*Informacion del modelo*\n\n"
        "Arquitectura : 64 -> 4 -> 10\n"
        "Activacion   : ReLU (oculta) + Softmax (salida)\n"
        "Perdida      : Entropia cruzada\n\n"
        "Dataset      : digitos 8x8 (scikit-learn)\n"
        "Clases       : 10 (digitos 0-9)\n"
        "Muestras     : ~1797 total, 80% train / 20% test\n\n"
        f"Exactitud en test : {acc_str}"
    )
    await update.message.reply_text(texto, parse_mode="Markdown")


async def cmd_entrenar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text("Entrenando... (200 epocas, puede tardar unos segundos).")
    try:
        red, acc = _entrenar_modelo(verbose=True)
        max_err, p99 = chequeo_gradiente()
        ok = "OK" if p99 < 1e-6 else "ADVERTENCIA: revisar backprop"
        texto = (
            f"*Reentrenamiento completado*\n\n"
            f"Exactitud en test : {acc:.4f} ({acc * 100:.1f} %)\n\n"
            f"Chequeo de gradiente:\n"
            f"  Error max : {max_err:.2e}\n"
            f"  Error p99 : {p99:.2e}  {ok}"
        )
        await update.message.reply_text(texto, parse_mode="Markdown")
    except Exception as exc:
        logger.exception("Error en /entrenar")
        await update.message.reply_text(f"Error durante el entrenamiento: {exc}")


async def cmd_clasificar(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    X_test = estado["X_test"]
    y_test = estado["y_test"]
    red    = estado["red"]

    if red is None or X_test is None:
        await update.message.reply_text("El modelo aun no esta listo. Usa /entrenar.")
        return

    idx   = random.randint(0, len(X_test) - 1)
    x     = X_test[idx : idx + 1]
    real  = int(y_test[idx])
    pred  = int(red.predict(x)[0])
    acierto = "Acierto" if pred == real else "Fallo"

    mean, std = estado["mean"], estado["std"]
    raw = np.clip(x[0] * std + mean, 0, 16).reshape(8, 8)

    chars = " .:-=+*#%@"
    ascii_img = "\n".join(
        "".join(chars[int(v / 16 * (len(chars) - 1))] for v in row)
        for row in raw
    )

    img_pil = Image.fromarray((raw / 16 * 255).astype(np.uint8), mode="L")
    img_pil = img_pil.resize((128, 128), Image.NEAREST)
    buf = io.BytesIO()
    img_pil.save(buf, format="PNG")
    buf.seek(0)

    texto = (
        f"*Clasificacion aleatoria (test)*\n\n"
        f"Prediccion : `{pred}`\n"
        f"Real       : `{real}`\n"
        f"Resultado  : {acierto}\n\n"
        f"ASCII:\n```\n{ascii_img}\n```"
    )
    await update.message.reply_photo(photo=buf, caption=texto, parse_mode="Markdown")


# --------------------------------------------------------------------------- #
# Comandos nuevos -- Fases del proyecto
# --------------------------------------------------------------------------- #

async def cmd_complejidad(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    texto = (
        "*Complejidad del entrenamiento MLP*\n\n"
        "Por cada epoca procesamos n muestras en mini-batches de B:\n"
        "  Forward  por batch : O(B*(d*h + h*k))\n"
        "  Backward por batch : O(B*(d*h + h*k))\n"
        "  Batches por epoca  : n/B\n\n"
        "Costo por epoca = O(n*(d*h + h*k)) = *O(n*h*(d+k))*\n"
        "Costo total     : *Theta(E * n * h * (d + k))*\n\n"
        "Con d=64, h=4, k=10, n~1437, E=200:\n"
        "  ~200 * 1437 * 4 * 74 = ~85 M operaciones\n\n"
        "Complejidad espacial:\n"
        "  Parametros : d*h + h + h*k + k = Theta(h*(d+k))\n"
        "  Con h=4    : 64*4+4+4*10+10 = 310 pesos (muy compacto)\n\n"
        "El tamano de batch B cancela: mas grande => menos pasos, "
        "mismo costo total."
    )
    await update.message.reply_text(texto, parse_mode="Markdown")

    fig, ok = _enviar_figura("tiempo_vs_h.png")
    if ok:
        await update.message.reply_photo(
            photo=fig,
            caption="Tiempo de entrenamiento vs h (neuronas ocultas)"
        )
        fig.close()
    else:
        await update.message.reply_text("(Grafica tiempo_vs_h.png no encontrada)")


async def cmd_quickselect(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text("Calculando...")
    try:
        from seleccion import mediana_quickselect, quickselect

        rng = np.random.default_rng(0)
        arr = rng.integers(0, 10_000, size=100_000).tolist()

        t0  = time.perf_counter()
        med = mediana_quickselect(arr)
        t   = time.perf_counter() - t0

        med_np = float(np.median(arr))
        coincide = abs(med - med_np) < 0.6   # diferencia <=0.5 es aceptable

        texto = (
            "*Quickselect -- mediana en O(n)*\n\n"
            f"n = 100 000 enteros aleatorios\n"
            f"Mediana Quickselect : {med}\n"
            f"Mediana np.median   : {med_np}\n"
            f"Coincidencia        : {'Si' if coincide else 'No'}\n"
            f"Tiempo              : {t * 1000:.1f} ms\n\n"
            "*Analisis de complejidad:*\n"
            "Recurrencia: T(n) = T(n/2) + Theta(n)\n"
            "Metodo Maestro: a=1, b=2, f(n)=Theta(n)\n"
            "  log_b(a) = log_2(1) = 0\n"
            "  f(n) = Omega(n^(0+1)) => caso 3\n"
            "Resultado: *T(n) = Theta(n)* (promedio)\n"
            "Peor caso (pivote siempre extremo): *Theta(n^2)*"
        )
        await update.message.reply_text(texto, parse_mode="Markdown")
    except Exception as exc:
        logger.exception("Error en /quickselect")
        await update.message.reply_text(f"Error: {exc}")


async def cmd_topk(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text("Calculando...")
    try:
        from seleccion import top_k_indices_heap, top_k_indices_sort

        rng = np.random.default_rng(1)
        losses = rng.random(50_000).tolist()
        k = 100

        t0 = time.perf_counter()
        top_k_indices_heap(losses, k)
        t_heap = time.perf_counter() - t0

        t0 = time.perf_counter()
        top_k_indices_sort(losses, k)
        t_sort = time.perf_counter() - t0

        texto = (
            f"*Top-k por perdida: heap vs sort*\n\n"
            f"n = 50 000, k = {k}\n\n"
            f"Heap (min-heap tamanio k) : {t_heap * 1000:.1f} ms\n"
            f"Sort (ordenar todo)       : {t_sort * 1000:.1f} ms\n"
            f"Speedup heap/sort         : {t_sort / max(t_heap, 1e-9):.1f}x\n\n"
            "*Complejidad:*\n"
            "  Heap : Theta(n * log k)  -- solo mantiene k elementos\n"
            "  Sort : Theta(n * log n)  -- ordena los n completos\n\n"
            "Con k<<n, el heap es mucho mas eficiente.\n"
            "En hard mining tipico k ~= 0.20*n, la ganancia es moderada."
        )
        await update.message.reply_text(texto, parse_mode="Markdown")

        fig, ok = _enviar_figura("f2_topk_vs_n.png")
        if ok:
            await update.message.reply_photo(
                photo=fig,
                caption="Top-k heap vs sort: tiempo segun n"
            )
            fig.close()
        else:
            await update.message.reply_text("(Grafica f2_topk_vs_n.png no encontrada)")
    except Exception as exc:
        logger.exception("Error en /topk")
        await update.message.reply_text(f"Error: {exc}")


async def cmd_ordenamiento(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text("Calculando...")
    try:
        from ordenamiento import heapsort, quicksort

        rng = np.random.default_rng(2)
        arr = rng.integers(0, 1_000_000, size=50_000).tolist()
        arr_np = np.array(arr)

        t0 = time.perf_counter()
        heapsort(arr)
        t_heap = time.perf_counter() - t0

        t0 = time.perf_counter()
        quicksort(arr)
        t_qs = time.perf_counter() - t0

        t0 = time.perf_counter()
        np.sort(arr_np)
        t_np = time.perf_counter() - t0

        texto = (
            f"*Comparacion de ordenamiento (n=50 000)*\n\n"
            f"Heapsort  : {t_heap * 1000:.1f} ms\n"
            f"Quicksort : {t_qs * 1000:.1f} ms\n"
            f"np.sort   : {t_np * 1000:.1f} ms\n\n"
            "*Analisis Metodo Maestro -- Quicksort:*\n"
            "T(n) = 2T(n/2) + Theta(n)\n"
            "  a=2, b=2 => log_b(a) = 1\n"
            "  f(n) = Theta(n) = Theta(n^1) => caso 2\n"
            "  *T(n) = Theta(n log n)* en promedio\n\n"
            "*Heapsort:*\n"
            "  Construccion heap (Floyd): Theta(n)\n"
            "  Extraccion n veces: Theta(n log n)\n"
            "  *Theta(n log n) en todos los casos*\n\n"
            "np.sort usa Timsort (hibrido), mas rapido en Python "
            "por estar implementado en C."
        )
        await update.message.reply_text(texto, parse_mode="Markdown")

        fig, ok = _enviar_figura("f4_sorts_vs_n.png")
        if ok:
            await update.message.reply_photo(
                photo=fig,
                caption="Heapsort vs Quicksort vs np.sort segun n"
            )
            fig.close()
        else:
            await update.message.reply_text("(Grafica f4_sorts_vs_n.png no encontrada)")
    except Exception as exc:
        logger.exception("Error en /ordenamiento")
        await update.message.reply_text(f"Error: {exc}")


async def cmd_estructuras(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text("Calculando estructuras de datos... (puede tardar ~30 s).")
    try:
        from cola_lotes import medir_tiempos_cola_vs_gen
        from hash_perdidas import medir_tiempos_hash_vs_recomp
        from poda import experimento_poda
        from train import exactitud

        # --- Cola de lotes (pocos epocas para que sea rapido) ---
        t_cola, t_gen = medir_tiempos_cola_vs_gen(n_hidden=4, epochs=20, seed=42)
        media_cola = np.mean(t_cola) * 1000
        media_gen  = np.mean(t_gen)  * 1000

        # --- Hash de perdidas ---
        t_hash, t_recomp = medir_tiempos_hash_vs_recomp(n_hidden=4, epochs=10, seed=42)
        media_hash   = np.mean(t_hash)   * 1000
        media_recomp = np.mean(t_recomp) * 1000

        # --- Poda ---
        red = estado["red"]
        X_test = estado["X_test"]
        y_test = estado["y_test"]
        if red is None:
            await update.message.reply_text("Entrena primero con /entrenar.")
            return

        ps = [0.0, 0.25, 0.50, 0.75, 0.90]
        _, _, accs_poda = experimento_poda(red, X_test, y_test, ps)

        lineas_poda = "\n".join(
            f"  sparsity={int(p*100):2d}% -> acc={a:.4f}"
            for p, a in zip(ps, accs_poda)
        )

        texto = (
            "*Estructuras de datos -- Fase 3*\n\n"
            "*ColaDeLotes (deque FIFO):*\n"
            f"  Cola    : {media_cola:.2f} ms/epoca\n"
            f"  Gen     : {media_gen:.2f} ms/epoca\n"
            "  Ambas son Theta(1) por lote; sin ganancia real\n\n"
            "*HashPerdidas (dict Python):*\n"
            f"  Hash    : {media_hash:.2f} ms/epoca\n"
            f"  Recomp  : {media_recomp:.2f} ms/epoca\n"
            "  Con h=4 el overhead del hash domina;\n"
            "  la ganancia crece con redes mas grandes\n\n"
            "*Poda por magnitud (Quickselect Theta(N)):*\n"
            + lineas_poda
        )
        await update.message.reply_text(texto, parse_mode="Markdown")

        fig, ok = _enviar_figura("f3_poda_exactitud.png")
        if ok:
            await update.message.reply_photo(
                photo=fig,
                caption="Exactitud vs sparsity (poda por magnitud)"
            )
            fig.close()
        else:
            await update.message.reply_text("(Grafica f3_poda_exactitud.png no encontrada)")
    except Exception as exc:
        logger.exception("Error en /estructuras")
        await update.message.reply_text(f"Error: {exc}")


async def cmd_knn(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    await update.message.reply_text("Calculando MLP vs k-NN... (puede tardar ~20 s).")
    try:
        from knn import KNN
        from train import exactitud

        X_train = estado["X_train"]
        y_train = estado["y_train"]
        X_test  = estado["X_test"]
        y_test  = estado["y_test"]
        red     = estado["red"]

        if red is None or X_train is None:
            await update.message.reply_text("Entrena primero con /entrenar.")
            return

        # MLP
        t0 = time.perf_counter()
        acc_mlp = exactitud(red, X_test, y_test)
        t_mlp   = time.perf_counter() - t0
        mem_mlp = (red.W1.nbytes + red.b1.nbytes +
                   red.W2.nbytes + red.b2.nbytes)

        # k-NN con k=3
        clf = KNN(k=3)
        clf.fit(X_train, y_train)
        t0 = time.perf_counter()
        acc_knn = clf.score(X_test, y_test)
        t_knn   = time.perf_counter() - t0
        mem_knn = clf.memoria_bytes()

        texto = (
            "*MLP vs k-NN (k=3)*\n\n"
            f"{'':12s} {'MLP':>10s} {'k-NN':>10s}\n"
            f"{'Exactitud':12s} {acc_mlp:>10.4f} {acc_knn:>10.4f}\n"
            f"{'T predict':12s} {t_mlp*1000:>9.1f}ms {t_knn*1000:>9.1f}ms\n"
            f"{'Memoria':12s} {mem_mlp:>9d}B {mem_knn:>9d}B\n\n"
            "*Trade-off:*\n"
            "  MLP : entrenamiento costoso Theta(E*n*h*(d+k)),\n"
            "        prediccion rapida Theta(h*(d+k)), poca memoria\n"
            "  k-NN: sin entrenamiento, prediccion lenta O(n*d)\n"
            "        almacena todos los datos (mucha memoria)\n"
            "  Para n grande, el MLP escala mucho mejor en produccion."
        )
        await update.message.reply_text(texto, parse_mode="Markdown")

        fig, ok = _enviar_figura("f4_comparacion_final.png")
        if ok:
            await update.message.reply_photo(
                photo=fig,
                caption="Comparacion final MLP vs k-NN"
            )
            fig.close()
        else:
            await update.message.reply_text("(Grafica f4_comparacion_final.png no encontrada)")
    except Exception as exc:
        logger.exception("Error en /knn")
        await update.message.reply_text(f"Error: {exc}")


# --------------------------------------------------------------------------- #
# Handler de fotos
# --------------------------------------------------------------------------- #
async def handler_foto(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    red = estado["red"]
    if red is None:
        await update.message.reply_text("El modelo aun no esta listo. Usa /entrenar.")
        return
    try:
        photo = update.message.photo[-1]
        file  = await context.bot.get_file(photo.file_id)
        img_bytes = await file.download_as_bytearray()

        img = Image.open(io.BytesIO(bytes(img_bytes))).convert("L")
        img = img.resize((8, 8), Image.LANCZOS)
        arr = np.array(img, dtype=np.float64)

        arr = 255.0 - arr
        arr = arr / 255.0 * 16.0
        x   = (arr.flatten() - estado["mean"]) / estado["std"]
        pred = int(red.predict(x.reshape(1, -1))[0])

        texto = (
            f"*Digito detectado: `{pred}`*\n\n"
            "Advertencia: el modelo se entreno con imagenes 8x8 sinteticas "
            "muy limpias. Con fotos reales la exactitud es limitada por "
            "diferencias de iluminacion, fondo y trazo."
        )
        await update.message.reply_text(texto, parse_mode="Markdown")
    except Exception as exc:
        logger.exception("Error procesando foto")
        await update.message.reply_text(
            f"No pude procesar la imagen: {exc}\n"
            "Envia una foto clara de un digito sobre fondo oscuro."
        )


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    token = os.environ.get("TELEGRAM_TOKEN")
    if not token:
        sys.exit(
            "ERROR: la variable de entorno TELEGRAM_TOKEN no esta definida.\n"
            "En Windows PowerShell:\n"
            "    $env:TELEGRAM_TOKEN='<tu_token>'; python bot.py"
        )

    logger.info("Entrenando el modelo al arrancar...")
    _entrenar_modelo(verbose=True)
    logger.info("Modelo listo. Exactitud en test: %.4f", estado["exactitud"])

    app = Application.builder().token(token).build()
    app.add_handler(CommandHandler("start",        cmd_start))
    app.add_handler(CommandHandler("help",         cmd_help))
    app.add_handler(CommandHandler("info",         cmd_info))
    app.add_handler(CommandHandler("entrenar",     cmd_entrenar))
    app.add_handler(CommandHandler("clasificar",   cmd_clasificar))
    app.add_handler(CommandHandler("complejidad",  cmd_complejidad))
    app.add_handler(CommandHandler("quickselect",  cmd_quickselect))
    app.add_handler(CommandHandler("topk",         cmd_topk))
    app.add_handler(CommandHandler("ordenamiento", cmd_ordenamiento))
    app.add_handler(CommandHandler("estructuras",  cmd_estructuras))
    app.add_handler(CommandHandler("knn",          cmd_knn))
    app.add_handler(MessageHandler(filters.PHOTO, handler_foto))

    logger.info("Bot en marcha (polling)...")
    app.run_polling()


if __name__ == "__main__":
    main()
