# ==============================================================================
# MÓDULO: agente_soporte.py
# PROPÓSITO: Agente inteligente de soporte operativo que coordina NLP, visión
#            por computadora y runbooks, registrando métricas de interacción.
# ==============================================================================

import time
from datetime import datetime, timezone
from motor_inferencia import predecir_intencion_texto_detallado
from clasificador_visual import clasificar_imagen_incidente_detallado
from base_conocimiento import intenciones_runbooks


class AgenteSoporteMultimodal:
    """Agente que orquesta el diagnóstico multimodal y acumula métricas operativas."""

    def __init__(self):
        self.metricas = {
            "total_consultas": 0,
            "consultas_multimodales": 0,
            "consultas_solo_texto": 0,
            "coherencia_alta": 0,
            "priorizacion_visual": 0,
            "priorizacion_textual": 0,
            "degradaciones_controladas": 0,
            "escalamientos_l3": 0,
            "consultas_desconocidas": 0,
            "suma_confianza_texto": 0.0,
            "suma_confianza_visual": 0.0,
            "total_inferencias_visuales": 0,
            "suma_latencia_ms": 0.0,
        }

    def _obtener_runbook(self, intencion: str, fallback_respuesta: str) -> dict:
        runbook = intenciones_runbooks.get(intencion)
        if runbook:
            return {
                "codigo_runbook": intencion.upper(),
                "diagnostico": runbook["diagnostico"],
                "acciones": runbook["acciones"],
                "respuesta": runbook["respuesta"],
            }
        return {
            "codigo_runbook": "FALLBACK-L1",
            "diagnostico": "Incidente no clasificado con suficiente certeza en el catálogo actual.",
            "acciones": [
                fallback_respuesta,
                "Solicitar más detalles del error o escalar con soporte especializado si persiste.",
            ],
            "respuesta": fallback_respuesta,
        }

    def diagnosticar(self, texto_usuario: str, ruta_imagen: str | None = None) -> dict:
        inicio = time.perf_counter()

        if not texto_usuario or not texto_usuario.strip():
            raise ValueError("El campo 'texto' es obligatorio para iniciar el diagnóstico.")

        detalle_txt = predecir_intencion_texto_detallado(texto_usuario.strip())
        intencion_txt = detalle_txt["intencion"]
        conf_txt = float(detalle_txt["confianza"])

        self.metricas["total_consultas"] += 1
        self.metricas["suma_confianza_texto"] += conf_txt
        if intencion_txt == "desconocida":
            self.metricas["consultas_desconocidas"] += 1

        resultado_visual = None
        estado_validacion = "MODALIDAD_UNICA_TEXTUAL"
        intencion_final = intencion_txt
        confianza_final = conf_txt

        ruta_limpia = ruta_imagen.strip() if ruta_imagen else ""
        if ruta_limpia:
            self.metricas["consultas_multimodales"] += 1
            try:
                detalle_vis = clasificar_imagen_incidente_detallado(ruta_limpia)
                clase_vis = detalle_vis["clase_visual"]
                conf_vis = float(detalle_vis["confianza"])
                intencion_vis = detalle_vis["intencion_asociada"]

                self.metricas["total_inferencias_visuales"] += 1
                self.metricas["suma_confianza_visual"] += conf_vis

                resultado_visual = {
                    "disponible": True,
                    "ruta_imagen": ruta_limpia,
                    "clase_visual": clase_vis,
                    "intencion_asociada": intencion_vis,
                    "confianza": round(conf_vis, 4),
                    "tensor_shape": detalle_vis["tensor_shape"],
                    "normalizacion": detalle_vis["normalizacion"],
                }

                # Política de decisión (Late Fusion / Agente)
                if intencion_txt == intencion_vis:
                    estado_validacion = "COHERENCIA_ALTA"
                    intencion_final = intencion_txt
                    confianza_final = round((conf_txt + conf_vis) / 2.0, 4)
                    self.metricas["coherencia_alta"] += 1
                elif conf_vis > conf_txt:
                    estado_validacion = "PRIORIZACION_VISUAL"
                    intencion_final = intencion_vis
                    confianza_final = round(conf_vis, 4)
                    self.metricas["priorizacion_visual"] += 1
                else:
                    estado_validacion = "PRIORIZACION_TEXTUAL"
                    intencion_final = intencion_txt
                    confianza_final = round(conf_txt, 4)
                    self.metricas["priorizacion_textual"] += 1

            except FileNotFoundError as exc:
                self.metricas["degradaciones_controladas"] += 1
                estado_validacion = "DEGRADACION_CONTROLADA"
                resultado_visual = {
                    "disponible": False,
                    "ruta_imagen": ruta_limpia,
                    "error": str(exc),
                }
        else:
            self.metricas["consultas_solo_texto"] += 1

        if intencion_final == "escalar_l3":
            self.metricas["escalamientos_l3"] += 1

        runbook_info = self._obtener_runbook(intencion_final, detalle_txt["respuesta"])
        latencia_ms = round((time.perf_counter() - inicio) * 1000.0, 2)
        self.metricas["suma_latencia_ms"] += latencia_ms

        return {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "entrada": {
                "texto": texto_usuario.strip(),
                "imagen": ruta_limpia or None,
            },
            "operacion_1_texto": {
                "tokens": detalle_txt["tokens"],
                "intencion": intencion_txt,
                "confianza": round(conf_txt, 4),
            },
            "operacion_2_vision": resultado_visual,
            "operacion_3_agente": {
                "estado_validacion": estado_validacion,
                "intencion_final": intencion_final,
                "confianza_final": round(confianza_final, 4),
                "runbook": runbook_info,
            },
            "latencia_ms": latencia_ms,
        }

    def obtener_metricas_chatbot(self) -> dict:
        total = self.metricas["total_consultas"]
        vis_total = self.metricas["total_inferencias_visuales"]
        coherentes = self.metricas["coherencia_alta"]
        multi_total = self.metricas["consultas_multimodales"]

        return {
            "total_consultas": total,
            "consultas_multimodales": multi_total,
            "consultas_solo_texto": self.metricas["consultas_solo_texto"],
            "confianza_promedio_texto": round(self.metricas["suma_confianza_texto"] / total, 4) if total else 0.0,
            "confianza_promedio_visual": round(self.metricas["suma_confianza_visual"] / vis_total, 4) if vis_total else 0.0,
            "tasa_coherencia_multimodal": round(coherentes / multi_total, 4) if multi_total else 0.0,
            "tasa_escalamiento_l3": round(self.metricas["escalamientos_l3"] / total, 4) if total else 0.0,
            "tasa_desconocidas": round(self.metricas["consultas_desconocidas"] / total, 4) if total else 0.0,
            "degradaciones_controladas": self.metricas["degradaciones_controladas"],
            "latencia_promedio_ms": round(self.metricas["suma_latencia_ms"] / total, 2) if total else 0.0,
        }


agente_global = AgenteSoporteMultimodal()