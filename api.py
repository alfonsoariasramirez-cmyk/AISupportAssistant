# ==============================================================================
# MÓDULO: api.py
# PROPÓSITO: Exponer servicios REST con Flask para inferencia textual, visual
#            y diagnóstico multimodal del agente con manejo de errores HTTP.
# ==============================================================================

import os
import tempfile
from flask import Flask, jsonify, request
from motor_inferencia import predecir_intencion_texto_detallado
from clasificador_visual import clasificar_imagen_incidente_detallado
from agente_soporte import agente_global

app = Flask(__name__)
UPLOAD_DIR = os.path.join(tempfile.gettempdir(), "iasupport_uploads")
os.makedirs(UPLOAD_DIR, exist_ok=True)


@app.get("/health")
def health():
    return jsonify({"status": "ok", "servicio": "IASupportAssistant API v2.0"}), 200


@app.post("/api/v1/predict/text")
def predict_text():
    payload = request.get_json(silent=True) or {}
    texto = payload.get("texto", "")
    if not isinstance(texto, str) or not texto.strip():
        return jsonify({"error": "El campo 'texto' es requerido y no puede estar vacío."}), 400

    try:
        resultado = predecir_intencion_texto_detallado(texto.strip())
        return jsonify({"status": "success", "data": resultado}), 200
    except Exception as exc:
        return jsonify({"error": f"Error en inferencia textual: {exc}"}), 500


@app.post("/api/v1/predict/image")
def predict_image():
    ruta_temporal = None
    try:
        if "imagen" in request.files and request.files["imagen"].filename:
            archivo = request.files["imagen"]
            fd, ruta_temporal = tempfile.mkstemp(suffix=".png", dir=UPLOAD_DIR)
            os.close(fd)
            archivo.save(ruta_temporal)
            ruta_a_evaluar = ruta_temporal
        else:
            payload = request.get_json(silent=True) or {}
            ruta_a_evaluar = (payload.get("ruta_imagen") or "").strip()

        if not ruta_a_evaluar:
            return jsonify({"error": "Debes enviar un archivo 'imagen' o 'ruta_imagen'."}), 400

        resultado = clasificar_imagen_incidente_detallado(ruta_a_evaluar)
        return jsonify({"status": "success", "data": resultado}), 200

    except FileNotFoundError as exc:
        return jsonify({"error": str(exc)}), 404
    except Exception as exc:
        return jsonify({"error": f"Error en clasificación visual: {exc}"}), 500
    finally:
        if ruta_temporal and os.path.exists(ruta_temporal):
            try:
                os.remove(ruta_temporal)
            except OSError:
                pass


@app.post("/api/v1/diagnose")
def diagnose_multimodal():
    ruta_temporal = None
    try:
        if request.content_type and "multipart/form-data" in request.content_type:
            texto = (request.form.get("texto") or "").strip()
            ruta_imagen = (request.form.get("ruta_imagen") or "").strip()
            if "imagen" in request.files and request.files["imagen"].filename:
                archivo = request.files["imagen"]
                fd, ruta_temporal = tempfile.mkstemp(suffix=".png", dir=UPLOAD_DIR)
                os.close(fd)
                archivo.save(ruta_temporal)
                ruta_imagen = ruta_temporal
        else:
            payload = request.get_json(silent=True) or {}
            texto = (payload.get("texto") or "").strip()
            ruta_imagen = (payload.get("ruta_imagen") or "").strip()

        if not texto:
            return jsonify({"error": "El campo 'texto' es obligatorio para el diagnóstico."}), 400

        diagnostico = agente_global.diagnosticar(texto, ruta_imagen or None)
        return jsonify({"status": "success", "data": diagnostico}), 200

    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Error en diagnóstico multimodal: {exc}"}), 500
    finally:
        if ruta_temporal and os.path.exists(ruta_temporal):
            try:
                os.remove(ruta_temporal)
            except OSError:
                pass


@app.get("/api/v1/metrics/chatbot")
def metrics_chatbot():
    return jsonify({"status": "success", "data": agente_global.obtener_metricas_chatbot()}), 200


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)