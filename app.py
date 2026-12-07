# ==============================================================================
# MÓDULO: app.py
# PROPÓSITO: Aplicación web interactiva con Streamlit para diagnóstico
#            multimodal, métricas de clasificación y métricas del chatbot.
# ==============================================================================

import os
import tempfile
import pandas as pd
import streamlit as st
from agente_soporte import agente_global
from clasificador_visual import asegurar_modelo_visual_disponible, MODELO_VISUAL_PATH

st.set_page_config(
    page_title="IASupportAssistant - Proyecto Final",
    page_icon="🤖",
    layout="wide",
)

SECCIONES = [
    "Diagnóstico Multimodal",
    "Métricas de Clasificación y Chatbot",
    "Estado de Servicios y Errores",
]


@st.cache_resource
def inicializar_sistema():
    try:
        import nltk
        for recurso in ["punkt", "punkt_tab", "stopwords"]:
            try:
                nltk.data.find(f"tokenizers/{recurso}" if "punkt" in recurso else f"corpora/{recurso}")
            except LookupError:
                nltk.download(recurso, quiet=True)
    except Exception:
        pass

    modelo_listo = asegurar_modelo_visual_disponible(MODELO_VISUAL_PATH)
    return agente_global, modelo_listo


agente, modelo_visual_listo = inicializar_sistema()

if "seccion_activa" not in st.session_state:
    st.session_state["seccion_activa"] = SECCIONES[0]
if "ultimo_diagnostico" not in st.session_state:
    st.session_state["ultimo_diagnostico"] = None
if "form_key" not in st.session_state:
    st.session_state["form_key"] = 0


def limpiar_consulta():
    st.session_state["ultimo_diagnostico"] = None
    st.session_state["form_key"] += 1


# --- ESTILOS MINIMALISTAS PARA BOTONES DE NAVEGACIÓN LATERAL ---
st.markdown(
    """
    <style>
        section[data-testid="stSidebar"] .stButton > button {
            width: 100%;
            text-align: left;
            justify-content: flex-start;
            border-radius: 8px;
            padding: 0.65rem 0.85rem;
            border: 1px solid #e2e8f0;
            background-color: transparent;
            color: #334155;
            font-weight: 500;
            transition: all 0.15s ease;
        }
        section[data-testid="stSidebar"] .stButton > button:hover {
            border-color: #94a3b8;
            background-color: #f8fafc;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="primary"] {
            background-color: #0f172a;
            border-color: #0f172a;
            color: #ffffff;
            font-weight: 600;
        }
        section[data-testid="stSidebar"] .stButton > button[kind="primary"]:hover {
            background-color: #1e293b;
            border-color: #1e293b;
            color: #ffffff;
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# --- BARRA LATERAL IZQUIERDA (BOTONES MINIMALISTAS) ---
with st.sidebar:
    st.markdown("### Navegación")
    for nombre_seccion in SECCIONES:
        es_activa = st.session_state["seccion_activa"] == nombre_seccion
        etiqueta = f"• {nombre_seccion}" if es_activa else nombre_seccion
        if st.button(
            etiqueta,
            key=f"nav_{nombre_seccion}",
            type="primary" if es_activa else "secondary",
            use_container_width=True,
        ):
            st.session_state["seccion_activa"] = nombre_seccion
            st.rerun()

    st.divider()
    st.caption("Portal Web de Facturación en la Nube (Oracle/SQL)")
    st.caption("NLP (TF-IDF + SVM) + Visión (ResNet50)")

seccion = st.session_state["seccion_activa"]

st.title("IASupportAssistant — Asistente Multimodal de Soporte L1/L2")

if not modelo_visual_listo:
    st.warning(
        "El modelo visual (.keras) aún no está disponible en disco. Verifica MODELO_VISUAL_URL o reintenta la descarga."
    )

if seccion == "Diagnóstico Multimodal":
    form_id = st.session_state["form_key"]
    col_izq, col_der = st.columns([1.2, 1])

    with col_izq:
        texto_incidente = st.text_area(
            "Describe el incidente operativo",
            placeholder="Ej. El pase a producción falló y se detuvo el despliegue...",
            height=110,
            key=f"texto_incidente_{form_id}",
        )
        archivo_imagen = st.file_uploader(
            "Adjunta una captura de pantalla del error (opcional)",
            type=["png", "jpg", "jpeg"],
            key=f"archivo_imagen_{form_id}",
        )
        ruta_manual = st.text_input(
            "O indica una ruta local de imagen (opcional)",
            placeholder="Ej. evidencias_test/captura_github_actions_fail.png",
            key=f"ruta_manual_{form_id}",
        )

        btn_col1, btn_col2 = st.columns([1, 1])
        with btn_col1:
            ejecutar_btn = st.button("Ejecutar Diagnóstico", type="primary", use_container_width=True)
        with btn_col2:
            st.button(
                "Nueva consulta / Limpiar",
                on_click=limpiar_consulta,
                use_container_width=True,
            )

    with col_der:
        st.info(
            "El agente evalúa primero el texto con TF-IDF + SVM, analiza la captura con ResNet50 "
            "si se adjunta y aplica reglas de coherencia o priorización para recuperar el runbook."
        )
        if archivo_imagen is not None:
            st.image(archivo_imagen, caption="Captura cargada", use_container_width=True)

    if ejecutar_btn:
        st.session_state["ultimo_diagnostico"] = None

        if not texto_incidente.strip():
            st.error("Por favor escribe la descripción del incidente antes de ejecutar el diagnóstico.")
        else:
            ruta_temp = None
            try:
                ruta_a_usar = ruta_manual.strip()
                if archivo_imagen is not None:
                    extension = os.path.splitext(archivo_imagen.name)[1] or ".png"
                    fd, ruta_temp = tempfile.mkstemp(suffix=extension)
                    os.close(fd)
                    with open(ruta_temp, "wb") as f:
                        f.write(archivo_imagen.getbuffer())
                    ruta_a_usar = ruta_temp

                with st.spinner("Analizando incidente con NLP, visión y agente..."):
                    salida = agente.diagnosticar(texto_incidente, ruta_a_usar or None)

                st.session_state["ultimo_diagnostico"] = salida

            except Exception as exc:
                st.error(f"Ocurrió un error al procesar la solicitud: {exc}")
            finally:
                if ruta_temp and os.path.exists(ruta_temp):
                    try:
                        os.remove(ruta_temp)
                    except OSError:
                        pass

    salida_actual = st.session_state.get("ultimo_diagnostico")
    if salida_actual:
        st.divider()
        st.success("Diagnóstico completado correctamente.")

        c1, c2, c3 = st.columns(3)
        op1 = salida_actual["operacion_1_texto"]
        op3 = salida_actual["operacion_3_agente"]
        c1.metric("Intención Texto (SVM)", op1["intencion"], f"{op1['confianza'] * 100:.1f}%")

        op2 = salida_actual["operacion_2_vision"]
        if op2 and op2.get("disponible"):
            c2.metric("Categoría Visual", op2["clase_visual"], f"{op2['confianza'] * 100:.1f}%")
        elif op2 and not op2.get("disponible"):
            c2.metric("Visión", "No disponible", "Degradación")
            st.warning(f"No se pudo procesar la imagen: {op2.get('error')}")
        else:
            c2.metric("Visión", "Sin imagen", "Solo texto")

        c3.metric("Decisión Agente", op3["estado_validacion"], f"{salida_actual['latencia_ms']} ms")

        with st.expander("Detalle de tokens y tensores"):
            st.write("**Tokens procesados:**", op1["tokens"])
            if op2 and op2.get("disponible"):
                st.write(
                    f"**Tensor de entrada:** `{op2['tensor_shape']}` | **Normalización:** `{op2['normalizacion']}`"
                )

        runbook = op3["runbook"]
        st.subheader(f"Runbook sugerido ({runbook['codigo_runbook']})")
        st.write(f"**Diagnóstico:** {runbook['diagnostico']}")
        st.write("**Acciones recomendadas:**")
        for idx, paso in enumerate(runbook["acciones"], start=1):
            st.markdown(f"{idx}. {paso}")

elif seccion == "Métricas de Clasificación y Chatbot":
    st.subheader("Métricas de Clasificación (Evidencias de Evaluación)")
    m_col1, m_col2 = st.columns(2)
    with m_col1:
        st.markdown("**Clasificador Textual — SVM Lineal vs. Naive Bayes (60 test)**")
        df_txt = pd.DataFrame({
            "Modelo": ["SVM Lineal", "Multinomial Naive Bayes"],
            "Accuracy": [0.9833, 0.9000],
            "Precision Macro": [0.9857, 0.9133],
            "Recall Macro": [0.9833, 0.9000],
            "F1-Score Macro": [0.9832, 0.9002],
        })
        st.dataframe(df_txt, use_container_width=True, hide_index=True)

    with m_col2:
        st.markdown("**Clasificador Visual — ResNet50 Transfer Learning (60 test)**")
        df_vis = pd.DataFrame({
            "Clase Visual": [
                "alerta_base_datos",
                "error_http_500",
                "fallo_pipeline_cicd",
                "terminal_logs_error",
            ],
            "Soporte": [15, 15, 15, 15],
            "Precision": [1.00, 1.00, 1.00, 1.00],
            "Recall": [1.00, 1.00, 1.00, 1.00],
            "F1-Score": [1.00, 1.00, 1.00, 1.00],
        })
        st.dataframe(df_vis, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("Métricas Operativas del Chatbot / Agente (Sesión Actual)")
    stats = agente.obtener_metricas_chatbot()
    s1, s2, s3, s4 = st.columns(4)
    s1.metric("Consultas atendidas", stats["total_consultas"])
    s2.metric("Confianza prom. texto", f"{stats['confianza_promedio_texto'] * 100:.1f}%")
    s3.metric("Coherencia multimodal", f"{stats['tasa_coherencia_multimodal'] * 100:.1f}%")
    s4.metric("Latencia promedio", f"{stats['latencia_promedio_ms']} ms")
    st.json(stats)

elif seccion == "Estado de Servicios y Errores":
    st.subheader("Endpoints REST disponibles en `api.py`")
    st.code(
        """GET  /health
POST /api/v1/predict/text      -> {"texto": "..."}
POST /api/v1/predict/image     -> multipart/form-data (imagen) o JSON {"ruta_imagen": "..."}
POST /api/v1/diagnose          -> texto + imagen/ruta_imagen
GET  /api/v1/metrics/chatbot   -> métricas acumuladas del agente""",
        language="text",
    )