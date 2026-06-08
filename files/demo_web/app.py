"""
Demo web para el MLP de dígitos 8×8.

Entrena una red fresca desde cero y muestra el progreso en tiempo real
mediante Server-Sent Events (SSE).

Ejecutar:
    python files/demo_web/app.py
    Abrir http://localhost:5000
"""

import sys
import os
import json

from flask import Flask, render_template, Response, request, stream_with_context
import numpy as np

# Añade files/ al path para importar el núcleo del proyecto
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from mlp import MLP
from data import cargar_datos, one_hot
from train import iterar_batches, exactitud
from gradient_check import chequeo_gradiente

app = Flask(__name__)

DEFAULTS = {"epocas": 200, "lr": 0.1, "batch_size": 32, "h": 4}


def _generar_eventos(epocas, lr, batch_size, h):
    """Generador SSE: entrena el MLP y emite un evento JSON por época."""

    def sse(datos):
        return f"data: {json.dumps(datos)}\n\n"

    yield sse({"tipo": "inicio", "epocas_total": epocas})

    X_train, y_train, X_test, y_test, _, _ = cargar_datos(seed=42)
    Y_train = one_hot(y_train, 10)

    red = MLP(n_input=64, n_hidden=int(h), n_output=10, seed=42)
    rng = np.random.default_rng(0)

    for ep in range(1, epocas + 1):
        for Xb, Yb in iterar_batches(X_train, Y_train, batch_size, rng):
            red.forward(Xb)
            grads = red.backward(Yb)
            red.sgd_step(grads, lr)

        perdida_ep = float(red.loss(X_train, Y_train))
        acc_test   = float(exactitud(red, X_test, y_test))

        yield sse({
            "tipo":     "epoca",
            "epoca":    ep,
            "perdida":  round(perdida_ep, 5),
            "acc_test": round(acc_test * 100, 2),
        })

    max_err, p99 = chequeo_gradiente()
    acc_final = float(exactitud(red, X_test, y_test))

    yield sse({
        "tipo":      "fin",
        "acc_final": round(acc_final * 100, 2),
        "gc_error":  float(p99),
    })


@app.route("/")
def index():
    return render_template("index.html", defaults=DEFAULTS)


@app.route("/entrenar")
def entrenar_stream():
    epocas     = int(request.args.get("epocas",     DEFAULTS["epocas"]))
    lr         = float(request.args.get("lr",        DEFAULTS["lr"]))
    batch_size = int(request.args.get("batch_size", DEFAULTS["batch_size"]))
    h          = int(request.args.get("h",           DEFAULTS["h"]))

    return Response(
        stream_with_context(_generar_eventos(epocas, lr, batch_size, h)),
        mimetype="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000, threaded=True)
