# ==============================================================================
# MÓDULO: base_conocimiento.py
# PROPÓSITO: Repositorio estructurado de conocimiento operativo (Runbooks).
# CONCEPTO IA: En sistemas híbridos de IA (Neuro-Simbólicos o Clasificación +
# Reglas de Negocio), el modelo de Machine Learning clasifica la "intención",
# mientras que la base de conocimiento garantiza que la respuesta entregada sea
# determinista, auditable y libre de alucinaciones.
# ==============================================================================

intenciones_runbooks = {
    "saludo": {
        "diagnostico": "Interacción inicial o saludo del analista en consola de soporte.",
        "acciones": [
            "Indicar el incidente operativo del portal de facturación o adjuntar captura.",
            "Compartir contexto relevante (error HTTP, job, base de datos o servicio)."
        ],
        "respuesta": (
            "Hola. Soy IASupportAssistant (v2 Multimodal). Estoy listo para apoyarte con "
            "incidentes del portal de facturación en la nube. Puedes describir el problema o "
            "adjuntar una captura de pantalla."
        ),
    },
    "reinicio_servicio": {
        "diagnostico": "Requerimiento de reinicio o recarga controlada de servicios web/aplicación.",
        "acciones": [
            "Verificar nodos activos en el balanceador antes de intervenir.",
            "Acceder por SSH y ejecutar: sudo systemctl reload-or-restart nginx && sudo systemctl restart billing_portal.service",
            "Confirmar disponibilidad del servicio y sesiones activas tras el reinicio."
        ],
        "respuesta": (
            "[RUNBOOK-WEB-01] Para reiniciar el web server sin perder sesiones activas durante "
            "picos de tráfico: 1) Verifica nodos activos en el balanceador. 2) Accede por SSH y "
            "ejecuta: 'sudo systemctl reload-or-restart nginx && sudo systemctl restart billing_portal.service'."
        ),
    },
    "logs_aplicacion": {
        "diagnostico": "Inspección de registros de aplicación o servidor web para aislar fallos.",
        "acciones": [
            "Ubicar los logs en /var/log/billing-portal/production.log y /var/log/nginx/error.log.",
            "Filtrar errores relevantes con: tail -n 100 -f /var/log/billing-portal/production.log | grep -iE \"ERROR|CFDI|TIMEOUT\"",
            "Registrar timestamp, ID de correlación y traza del evento detectado."
        ],
        "respuesta": (
            "[RUNBOOK-LOG-02] Los registros del portal de facturación se almacenan en "
            "'/var/log/billing-portal/production.log' y '/var/log/nginx/error.log'. Ejecuta: "
            "'tail -n 100 -f /var/log/billing-portal/production.log | grep -iE \"ERROR|CFDI|TIMEOUT\"'."
        ),
    },
    "error_500": {
        "diagnostico": "Fallo interno del servidor (HTTP 500) por saturación de recursos o excepciones.",
        "acciones": [
            "Revisar uso de memoria y CPU en el servidor (ej. free -h) y saturación de workers.",
            "Escalar instancias en el grupo de autoescalado si existe pico de concurrencia.",
            "Inspeccionar excepciones de timbrado o aplicación en los logs."
        ],
        "respuesta": (
            "[RUNBOOK-HTTP-500] El Error 500 indica saturación de workers o memoria en el web server "
            "ante picos de usuarios. Verifica uso de RAM ('free -h'), escala instancias en el grupo de "
            "autoescalado y revisa excepciones de timbrado en los logs."
        ),
    },
    "despliegue_fallido": {
        "diagnostico": "Interrupción o fallo en flujo CI/CD durante despliegue de versión.",
        "acciones": [
            "Verificar logs del job fallido en GitHub Actions / pipeline CI/CD.",
            "Validar variables de entorno, secretos y conectividad hacia la nube.",
            "Ejecutar rollback controlado al último tag/versión estable y validar contenedores."
        ],
        "respuesta": (
            "[RUNBOOK-CICD-04] Si el pipeline de GitHub Actions falló: 1) Revisa el job fallido en "
            "la pestaña Actions. 2) Valida variables de entorno y secretos de conexión a la nube. "
            "3) Si el ambiente quedó inconsistente, ejecuta el workflow 'Rollback-Production'."
        ),
    },
    "bloqueo_cuenta": {
        "diagnostico": "Bloqueo de autenticación o acceso de usuario en directorio de identidad.",
        "acciones": [
            "Ingresar al portal de Azure AD -> Usuarios y localizar la cuenta afectada.",
            "Seleccionar 'Desbloquear inicio de sesión' y restablecer contraseña temporal.",
            "Confirmar con el usuario que el acceso al portal quedó restablecido."
        ],
        "respuesta": (
            "[RUNBOOK-IAM-05] Para desbloquear cuentas de usuarios o analistas: ingresa al portal de "
            "Azure AD -> Usuarios -> busca el correo corporativo -> selecciona 'Desbloquear inicio de sesión' "
            "y ejecuta 'Restablecer contraseña temporal'."
        ),
    },
    "base_datos_lenta": {
        "diagnostico": "Latencia elevada, bloqueos o timeouts en base de datos Oracle/SQL.",
        "acciones": [
            "Revisar el pool de conexiones activas y sesiones concurrentes.",
            "Consultar bloqueos (v$session / sys.dm_exec_requests) sobre tablas de facturación.",
            "Escalar temporalmente IOPS o vCores de la instancia si persiste la saturación."
        ],
        "respuesta": (
            "[RUNBOOK-DB-06] Ante lentitud o timeouts en Oracle/SQL en la nube por cierres de mes: "
            "1) Revisa el pool de conexiones activas. 2) Consulta bloqueos ('v$session' / 'sys.dm_exec_requests') "
            "en tablas de facturación. 3) Escala temporalmente las IOPS/vCores de la instancia."
        ),
    },
    "certificados_ssl": {
        "diagnostico": "Problema de vigencia, cadena o configuración de certificados TLS/SSL.",
        "acciones": [
            "Generar un nuevo CSR con OpenSSL y solicitar la emisión con la autoridad certificadora.",
            "Instalar los archivos .crt y .key actualizados en /etc/nginx/ssl/.",
            "Validar configuración con 'sudo nginx -t' y recargar con 'sudo systemctl reload nginx'."
        ],
        "respuesta": (
            "[RUNBOOK-SEC-07] Para renovar certificados SSL vencidos: 1) Genera un nuevo CSR con OpenSSL. "
            "2) Tramita la firma con la autoridad certificadora. 3) Carga el archivo .crt y .key en "
            "'/etc/nginx/ssl/' y ejecuta 'sudo nginx -t && sudo systemctl reload nginx'."
        ),
    },
    "escalar_l3": {
        "diagnostico": "Incidente que requiere escalamiento técnico especializado a nivel L3.",
        "acciones": [
            "Reunir ID de correlación, traza de error y evidencia visual del incidente.",
            "Asignar el ticket en ServiceNow al grupo 'Cloud-Billing-L3-Architecture' con prioridad Alta.",
            "Notificar el contexto del caso al equipo L3 para seguimiento inmediato."
        ],
        "respuesta": (
            "[RUNBOOK-ESC-08] Escalamiento formal generado: adjunta el ID de correlación, traza de error "
            "y captura diagnóstica. Asigna el ticket en ServiceNow al grupo 'Cloud-Billing-L3-Architecture' "
            "con prioridad Alta."
        ),
    },
    "despedida": {
        "diagnostico": "Cierre de sesión o despedida del analista tras atender el incidente.",
        "acciones": [
            "Documentar la causa raíz y el tiempo de recuperación (MTTR) en el ticket.",
            "Verificar que el estado del incidente quede registrado correctamente."
        ],
        "respuesta": (
            "¡Hasta luego! Recuerda documentar la causa raíz y el tiempo de recuperación (MTTR) "
            "en el ticket correspondiente."
        ),
    },
}