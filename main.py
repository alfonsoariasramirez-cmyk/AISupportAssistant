# ==============================================================================
# MÓDULO: main.py
# PROPÓSITO: Orquestador Multimodal (Fusión Tardía / Late Fusion).
# CONCEPTO IA:
#   En sistemas de IA Multimodal existen dos estrategias principales de fusión:
#   - Early Fusion (Fusión Temprana): Concatenar los vectores TF-IDF y los
#     embeddings visuales antes de un único clasificador.
#   - Late Fusion (Fusión Tardía - implementada aquí): Cada modalidad (texto e
#     imagen) es procesada por su propio modelo especializado (SVM y ResNet50) y
#     un módulo de decisión combina sus predicciones y niveles de confianza.
# ==============================================================================

from motor_inferencia import predecir_intencion_texto_detallado
from clasificador_visual import clasificar_imagen_incidente_detallado
from base_conocimiento import intenciones_runbooks


def _imprimir_runbook_estructurado(intencion: str, fallback_texto: str):
    """Imprime Diagnóstico y Acción recomendada numerada desde la base de conocimiento."""
    runbook = intenciones_runbooks.get(intencion)
    if runbook:
        print(f"> Diagnóstico         : {runbook['diagnostico']}")
        print("> Acción recomendada  :")
        for idx, paso in enumerate(runbook["acciones"], start=1):
            print(f"  {idx}. {paso}")
    else:
        print("> Diagnóstico         : Incidente no clasificado con suficiente certeza.")
        print("> Acción recomendada  :")
        print(f"  1. {fallback_texto}")


def procesar_consulta_multimodal(texto_usuario: str, ruta_imagen: str = None):
    """
    Coordina la ejecución de los 3 pasos del flujo multimodal en formato v2.0:
      OPERACIÓN 1: Procesamiento e inferencia de texto (NLP + SVM).
      OPERACIÓN 2: Clasificación visual (CNN ResNet50).
      OPERACIÓN 3: Interpretación multimodal y respuesta operativa.
    """
    print("\n" + "=" * 78)
    print("  IASupportAssistant v2.0 — Diagnóstico Multimodal (Texto + Visión)")
    print("=" * 78)
    print(f'[Entrada Analista - Texto] : "{texto_usuario}"')
    ruta_limpia = ruta_imagen.strip() if ruta_imagen else ""
    print(f"[Entrada Analista - Imagen]: {ruta_limpia if ruta_limpia else 'No adjunta'}")

    # --- OPERACIÓN 1: TEXTO ---
    detalle_txt = predecir_intencion_texto_detallado(texto_usuario)
    tokens_txt = detalle_txt["tokens"]
    intencion_txt = detalle_txt["intencion"]
    conf_txt = detalle_txt["confianza"]
    resp_txt = detalle_txt["respuesta"]

    print("\n--- [OPERACIÓN 1: PROCESAMIENTO E INFERENCIA DE TEXTO (NLP + SVM)] ---")
    print(f"> Tokens procesados : {tokens_txt}")
    print(f"> Intención detectada : {intencion_txt} (Confianza: {conf_txt * 100:.1f} %)")

    # --- OPERACIÓN 2 y 3: VISIÓN + INTERPRETACIÓN MULTIMODAL ---
    if ruta_limpia:
        try:
            detalle_vis = clasificar_imagen_incidente_detallado(ruta_limpia)
            clase_vis = detalle_vis["clase_visual"]
            conf_vis = detalle_vis["confianza"]
            intencion_vis = detalle_vis["intencion_asociada"]
            tensor_shape = detalle_vis["tensor_shape"]
            normalizacion = detalle_vis["normalizacion"]

            print("\n--- [OPERACIÓN 2: CLASIFICACIÓN VISUAL (CNN ResNet50)] ---")
            print(f"> Tensor de entrada : {tensor_shape} | Normalización: {normalizacion}")
            print(f"> Categoría visual  : {clase_vis} (Confianza: {conf_vis * 100:.1f} %)")

            print("\n--- [OPERACIÓN 3: INTERPRETACIÓN MULTIMODAL Y RESPUESTA OPERATIVA] ---")
            if intencion_txt == intencion_vis:
                print(
                    f"> Estado de validación: COHERENCIA ALTA (Texto y evidencia visual coinciden en '{intencion_txt}')."
                )
                intencion_final = intencion_txt
            elif conf_vis > conf_txt:
                print(
                    f"> Estado de validación: PRIORIZACIÓN VISUAL ({clase_vis} supera en confianza a '{intencion_txt}')."
                )
                intencion_final = intencion_vis
            else:
                print(
                    f"> Estado de validación: PRIORIZACIÓN TEXTUAL ('{intencion_txt}' supera en confianza a {clase_vis})."
                )
                intencion_final = intencion_txt

            _imprimir_runbook_estructurado(intencion_final, resp_txt)

        except FileNotFoundError as e:
            print("\n--- [OPERACIÓN 2: CLASIFICACIÓN VISUAL (CNN ResNet50)] ---")
            print(f"> Error de carga     : {e}")

            print("\n--- [OPERACIÓN 3: INTERPRETACIÓN MULTIMODAL Y RESPUESTA OPERATIVA] ---")
            print("> Estado de validación: DEGRADACIÓN CONTROLADA (Resolución solo por modalidad textual).")
            _imprimir_runbook_estructurado(intencion_txt, resp_txt)
    else:
        print("\n--- [OPERACIÓN 2: CLASIFICACIÓN VISUAL (CNN ResNet50)] ---")
        print("> Estado visual     : Sin evidencia gráfica adjunta.")

        print("\n--- [OPERACIÓN 3: INTERPRETACIÓN MULTIMODAL Y RESPUESTA OPERATIVA] ---")
        print("> Estado de validación: MODALIDAD ÚNICA TEXTUAL (Resolución por clasificador SVM).")
        _imprimir_runbook_estructurado(intencion_txt, resp_txt)

    print("=" * 78 + "\n")


def ejecutar_pipeline():
    """Bucle interactivo principal de consola (CLI) para atención de analistas L1/L2."""
    print("=================================================================")
    print("  IASupportAssistant v2.0 - Asistente Multimodal de Soporte L1/L2")
    print("  Dominio: Portal Web de Facturación en la Nube (Oracle/SQL)")
    print("  (Escribe 'salir' en la consulta para terminar)")
    print("=================================================================")

    while True:
        entrada_texto = input("\n¿Dime qué incidente operativo reportas?: ")
        if entrada_texto.lower().strip() == "salir":
            print("Apagando Asistente Multimodal... ¡Hasta luego!")
            break

        entrada_imagen = input("Ruta de captura de pantalla del error (Enter para omitir): ")
        procesar_consulta_multimodal(entrada_texto, entrada_imagen)


if __name__ == "__main__":
    ejecutar_pipeline()