# Bot de Telegram — Clasificador de dígitos MLP

Bot que usa el MLP entrenado desde cero (NumPy) sobre dígitos 8×8.

## Instalación

```bash
cd files/telegram_bot
pip install -r requirements.txt
```

## Ejecución

**Linux / macOS**
```bash
TELEGRAM_TOKEN=<tu_token> python bot.py
```

**Windows PowerShell**
```powershell
$env:TELEGRAM_TOKEN = '<tu_token>'
python bot.py
```

El token **nunca** se escribe en el código. Si `TELEGRAM_TOKEN` no está
definido, el bot imprime un error claro y no arranca.

## Qué hace al iniciar

Entrena una sola vez el MLP (64→4→10, lr=0.10, 200 épocas, B=32) y guarda
en memoria la red, la exactitud en test y los parámetros de estandarización.

## Comandos

| Comando       | Descripción |
|---------------|-------------|
| `/start`      | Presentación y lista de comandos |
| `/help`       | Ayuda detallada + advertencia de dominio |
| `/info`       | Arquitectura, dataset y exactitud en test |
| `/entrenar`   | Reentrena y muestra exactitud + chequeo de gradiente |
| `/clasificar` | Imagen aleatoria del test: predicción vs etiqueta real + PNG ampliado |

También puedes **enviar una foto** de un dígito escrito a mano; el bot la
convierte a 8×8 escala de grises y la clasifica.

> ⚠️ Con fotos reales la exactitud es limitada por diferencia de dominio
> (el modelo se entrenó con imágenes sintéticas muy limpias de 8×8).
