# ==============================================================================
# MÓDULO: clasificador_visual.py
# PROPÓSITO: Clasificación de capturas de pantalla de incidentes mediante CNN
#            y Transfer Learning (Aprendizaje por Transferencia).
# CONCEPTO IA:
#   Entrenar una Red Neuronal Convolucional (CNN) profunda desde cero requiere
#   miles de imágenes y alto cómputo. Con Transfer Learning reutilizamos
#   ResNet50 (preentrenada en 1.4 millones de imágenes de ImageNet) como
#   extractor automático de características visuales (bordes, bloques de texto,
#   ventanas, gráficos), congelando sus pesos y entrenando únicamente una capa
#   clasificadora final adaptada a nuestras 4 categorías de errores operativos.
# ==============================================================================
import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import urllib.request
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras import layers, models
from tensorflow.keras.utils import load_img, img_to_array
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

CLASES_VISUALES = [
    "alerta_base_datos",
    "error_http_500",
    "fallo_pipeline_cicd",
    "terminal_logs_error",
]

MAPEO_VISUAL_A_INTENCION = {
    "alerta_base_datos": "base_datos_lenta",
    "error_http_500": "error_500",
    "fallo_pipeline_cicd": "despliegue_fallido",
    "terminal_logs_error": "logs_aplicacion",
}

MODELO_VISUAL_PATH = "modelo_visual_resnet50.keras"
MODELO_VISUAL_URL_DEFAULT = (
    "https://github.com/alfonsoariasramirez-cmyk/AISupportAssistant/"
    "releases/download/v2.0-modelo-visual/modelo_visual_resnet50.keras"
)


def _obtener_url_modelo_visual() -> str:
    """Obtiene la URL del modelo visual desde entorno, Streamlit Secrets o valor por defecto."""
    url_env = os.getenv("MODELO_VISUAL_URL", "").strip()
    if url_env:
        return url_env

    try:
        import streamlit as st
        if "MODELO_VISUAL_URL" in st.secrets:
            url_secret = str(st.secrets["MODELO_VISUAL_URL"]).strip()
            if url_secret:
                return url_secret
    except Exception:
        pass

    return MODELO_VISUAL_URL_DEFAULT


def asegurar_modelo_visual_disponible(ruta_destino: str = MODELO_VISUAL_PATH) -> bool:
    """
    Verifica si existe el archivo .keras local; si no existe, intenta descargarlo
    desde la URL configurada. Devuelve True si queda disponible en disco.
    """
    if os.path.exists(ruta_destino) and os.path.getsize(ruta_destino) > 0:
        return True

    url = _obtener_url_modelo_visual()
    if not url:
        return False

    try:
        carpeta = os.path.dirname(ruta_destino)
        if carpeta:
            os.makedirs(carpeta, exist_ok=True)

        ruta_temp = f"{ruta_destino}.descargando"
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "IASupportAssistant/2.0"},
        )
        with urllib.request.urlopen(req, timeout=180) as respuesta, open(ruta_temp, "wb") as salida:
            while True:
                bloque = respuesta.read(1024 * 1024)
                if not bloque:
                    break
                salida.write(bloque)

        os.replace(ruta_temp, ruta_destino)
        return os.path.exists(ruta_destino) and os.path.getsize(ruta_destino) > 0
    except Exception as exc:
        ruta_temp = f"{ruta_destino}.descargando"
        if os.path.exists(ruta_temp):
            try:
                os.remove(ruta_temp)
            except OSError:
                pass
        print(f"[AVISO] No se pudo descargar '{ruta_destino}' desde '{url}': {exc}")
        return False


def _imprimir_tablas_evaluacion_visual(y_true, y_pred, clases):
    """Imprime la tabla de métricas por clase visual y la matriz de confusión alineadas."""
    indices = list(range(len(clases)))
    prec, rec, f1, soporte = precision_recall_fscore_support(
        y_true, y_pred, labels=indices, zero_division=0
    )
    acc_global = float(accuracy_score(y_true, y_pred))
    macro_prec = float(np.mean(prec))
    macro_rec = float(np.mean(rec))
    macro_f1 = float(np.mean(f1))

    print("\n=== MÉTRICAS DEL CLASIFICADOR VISUAL POR CLASE (RESNET50) ===")
    print(f"Accuracy Global: {acc_global:.4f}\n")

    ancho_clase = max(
        len("Global / Promedio Macro"), max(len(str(c)) for c in clases)
    )
    encabezado = (
        f"{'Clase Visual':<{ancho_clase}} | "
        f"{'Soporte (Test)':>14} | "
        f"{'Precision':>9} | "
        f"{'Recall':>8} | "
        f"{'F1-Score':>8}"
    )
    separador = "-" * len(encabezado)
    print(encabezado)
    print(separador)

    for i, clase in enumerate(clases):
        print(
            f"{str(clase):<{ancho_clase}} | "
            f"{int(soporte[i]):>14} | "
            f"{prec[i]:>9.2f} | "
            f"{rec[i]:>8.2f} | "
            f"{f1[i]:>8.2f}"
        )

    print(separador)
    print(
        f"{'Global / Promedio Macro':<{ancho_clase}} | "
        f"{int(soporte.sum()):>14} | "
        f"{macro_prec:>9.2f} | "
        f"{macro_rec:>8.2f} | "
        f"{macro_f1:>8.2f}"
    )

    print("\n=== MATRIZ DE CONFUSIÓN (REAL \\ PREDICCIÓN) ===")
    cm = confusion_matrix(y_true, y_pred, labels=indices)
    ancho_col = max(len(str(c)) for c in clases)
    encabezado_cm = f"{'Real \\ Predicción':<{ancho_clase}} | " + " | ".join(
        f"{str(c):>{ancho_col}}" for c in clases
    )
    separador_cm = "-" * len(encabezado_cm)
    print(encabezado_cm)
    print(separador_cm)

    for i, clase in enumerate(clases):
        fila_vals = " | ".join(
            f"{int(cm[i, j]):>{ancho_col}}" for j in range(len(clases))
        )
        print(f"{str(clase):<{ancho_clase}} | {fila_vals}")


def construir_modelo_resnet50(num_clases: int = 4):
    """
    Ensambla la arquitectura de Visión por Computadora usando Functional API de Keras:
      Entrada (224x224x3) -> Data Augmentation -> Preprocess ResNet50 ->
      Base ResNet50 (Congelada) -> GlobalAveragePooling2D -> Dropout -> Dense Softmax.
    """
    data_augmentation = tf.keras.Sequential([
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.1),
        layers.RandomContrast(0.1),
    ], name="data_augmentation")

    base_model = ResNet50(
        weights="imagenet",
        include_top=False,
        input_shape=(224, 224, 3),
    )
    base_model.trainable = False

    inputs = tf.keras.Input(shape=(224, 224, 3))
    x = data_augmentation(inputs)
    x = preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(num_clases, activation="softmax")(x)

    modelo = models.Model(inputs, outputs, name="ResNet50_SoporteOperativo")
    modelo.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-3),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return modelo


def entrenar_y_evaluar_visual(directorio_dataset: str = "dataset_imagenes"):
    """
    Entrena el modelo visual a partir de directorios organizados por clase
    (dataset_imagenes/train, val, test) y muestra las tablas de evaluación.
    """
    if not os.path.exists(directorio_dataset):
        print(f"[AVISO] No se encontró la carpeta '{directorio_dataset}'.")
        print(
            "Se inicializará y guardará la arquitectura base ResNet50 compilada para pruebas de flujo."
        )
        modelo = construir_modelo_resnet50(len(CLASES_VISUALES))
        modelo.save(MODELO_VISUAL_PATH)
        return modelo

    train_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(directorio_dataset, "train"),
        image_size=(224, 224),
        batch_size=32,
        label_mode="categorical",
        shuffle=True,
    )
    val_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(directorio_dataset, "val"),
        image_size=(224, 224),
        batch_size=32,
        label_mode="categorical",
        shuffle=False,
    )
    test_ds = tf.keras.utils.image_dataset_from_directory(
        os.path.join(directorio_dataset, "test"),
        image_size=(224, 224),
        batch_size=32,
        label_mode="categorical",
        shuffle=False,
    )

    modelo = construir_modelo_resnet50(len(CLASES_VISUALES))
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=3, restore_best_weights=True
    )

    modelo.fit(train_ds, validation_data=val_ds, epochs=15, callbacks=[early_stop])
    modelo.save(MODELO_VISUAL_PATH)

    y_true = []
    y_pred = []
    for imgs, labels in test_ds:
        preds = modelo.predict(imgs, verbose=0)
        y_true.extend(np.argmax(labels.numpy(), axis=1))
        y_pred.extend(np.argmax(preds, axis=1))

    clases_detectadas = getattr(test_ds, "class_names", CLASES_VISUALES)
    _imprimir_tablas_evaluacion_visual(y_true, y_pred, clases_detectadas)

    return modelo


def clasificar_imagen_incidente_detallado(ruta_imagen: str):
    """
    Realiza inferencia visual sobre una captura de pantalla individual y devuelve
    también información del tensor de entrada y normalización.
    """
    if not os.path.exists(ruta_imagen):
        raise FileNotFoundError(f"La imagen '{ruta_imagen}' no existe.")

    disponible = asegurar_modelo_visual_disponible(MODELO_VISUAL_PATH)
    if disponible and os.path.exists(MODELO_VISUAL_PATH):
        modelo = tf.keras.models.load_model(MODELO_VISUAL_PATH)
    else:
        raise RuntimeError(
            f"No se pudo cargar ni descargar '{MODELO_VISUAL_PATH}' desde el Release."
        )

    img = load_img(ruta_imagen, target_size=(224, 224))
    img_array = img_to_array(img)
    img_batch = np.expand_dims(img_array, axis=0)

    predicciones = modelo.predict(img_batch, verbose=0)[0]
    idx_max = int(np.argmax(predicciones))
    clase_visual = CLASES_VISUALES[idx_max]
    confianza = float(predicciones[idx_max])
    intencion_asociada = MAPEO_VISUAL_A_INTENCION[clase_visual]

    return {
        "clase_visual": clase_visual,
        "confianza": confianza,
        "intencion_asociada": intencion_asociada,
        "tensor_shape": tuple(img_batch.shape),
        "normalizacion": "ResNet50",
    }


def clasificar_imagen_incidente(ruta_imagen: str):
    """Mantiene la firma original devolviendo (clase_visual, confianza, intencion_asociada)."""
    detalle = clasificar_imagen_incidente_detallado(ruta_imagen)
    return (
        detalle["clase_visual"],
        detalle["confianza"],
        detalle["intencion_asociada"],
    )


if __name__ == "__main__":
    entrenar_y_evaluar_visual()