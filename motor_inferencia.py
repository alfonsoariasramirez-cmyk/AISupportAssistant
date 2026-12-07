# ==============================================================================
# MÓDULO: motor_inferencia.py
# PROPÓSITO: Representación vectorial TF-IDF y clasificación supervisada de texto.
# CONCEPTO IA:
#   - TF-IDF (Term Frequency - Inverse Document Frequency): Pondera qué tan
#     importante es una palabra en una consulta respecto a todo el dataset.
#     Palabras muy frecuentes en todas las clases (ej. "portal") reciben menor
#     peso que términos discriminativos (ej. "ssl", "oracle", "500").
#   - SVM (Support Vector Machine): Encuentra el hiperplano óptimo en un espacio
#     de alta dimensión que maximiza el margen de separación entre las 10 clases.
# ==============================================================================

import os
import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import SVC
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from preprocesamiento import limpiar_texto, obtener_tokens_procesados
from base_conocimiento import intenciones_runbooks

MODELO_PATH = "modelo_nlp_svm.joblib"
VECTORIZER_PATH = "vectorizador_tfidf.joblib"


def _imprimir_dos_tablas_lado_a_lado(y_test, y_pred_nb, y_pred_svm):
    """Imprime únicamente las dos tablas comparativas con columnas perfectamente alineadas."""
    acc_nb = accuracy_score(y_test, y_pred_nb)
    acc_svm = accuracy_score(y_test, y_pred_svm)

    clases = sorted(np.unique(y_test))
    prec_svm, rec_svm, f1_svm, soporte = precision_recall_fscore_support(
        y_test, y_pred_svm, labels=clases, zero_division=0
    )
    prec_nb, rec_nb, f1_nb, _ = precision_recall_fscore_support(
        y_test, y_pred_nb, labels=clases, zero_division=0
    )

    macro_prec_svm = float(np.mean(prec_svm))
    macro_rec_svm = float(np.mean(rec_svm))
    macro_f1_svm = float(np.mean(f1_svm))

    macro_prec_nb = float(np.mean(prec_nb))
    macro_rec_nb = float(np.mean(rec_nb))
    macro_f1_nb = float(np.mean(f1_nb))

    # 1. Reporte comparativo global con cada métrica lado a lado (SVM vs NB)
    print("=== REPORTE COMPARATIVO DE MÉTRICAS (TF-IDF) ===")
    print(
        f"{'Metrica':<20} | {'SVM_Lineal':>10} | {'Naive_Bayes':>11} | {'Diferencia_SVM_NB':>17}"
    )
    print("-" * 67)
    filas_globales = [
        ("Accuracy", acc_svm, acc_nb),
        ("Precision (Macro)", macro_prec_svm, macro_prec_nb),
        ("Recall (Macro)", macro_rec_svm, macro_rec_nb),
        ("F1-Score (Macro)", macro_f1_svm, macro_f1_nb),
    ]
    for nombre_metrica, val_svm, val_nb in filas_globales:
        diff = val_svm - val_nb
        print(
            f"{nombre_metrica:<20} | {val_svm:>10.4f} | {val_nb:>11.4f} | {diff:>17.4f}"
        )

    # 2. Tabla comparativa detallada por intención con cada métrica lado a lado
    print("\n=== TABLA COMPARATIVA DETALLADA POR INTENCIÓN (SVM vs NAIVE BAYES) ===")
    ancho_intencion = max(len("Promedio Macro / Total"), max(len(str(c)) for c in clases))
    encabezado = (
        f"{'Intencion':<{ancho_intencion}} | "
        f"{'Soporte':>7} | "
        f"{'Prec_SVM|NB':^13} | "
        f"{'Rec_SVM|NB':^13} | "
        f"{'F1_SVM|NB':^13} | "
        f"{'Delta_F1':>8}"
    )
    separador = "-" * len(encabezado)
    print(encabezado)
    print(separador)

    for i, clase in enumerate(clases):
        prec_str = f"{prec_svm[i]:.2f} | {prec_nb[i]:.2f}"
        rec_str = f"{rec_svm[i]:.2f} | {rec_nb[i]:.2f}"
        f1_str = f"{f1_svm[i]:.2f} | {f1_nb[i]:.2f}"
        delta_f1 = f1_svm[i] - f1_nb[i]
        print(
            f"{str(clase):<{ancho_intencion}} | "
            f"{int(soporte[i]):>7} | "
            f"{prec_str:^13} | "
            f"{rec_str:^13} | "
            f"{f1_str:^13} | "
            f"{delta_f1:>8.2f}"
        )

    print(separador)
    prec_macro_str = f"{macro_prec_svm:.2f} | {macro_prec_nb:.2f}"
    rec_macro_str = f"{macro_rec_svm:.2f} | {macro_rec_nb:.2f}"
    f1_macro_str = f"{macro_f1_svm:.2f} | {macro_f1_nb:.2f}"
    delta_macro = macro_f1_svm - macro_f1_nb
    print(
        f"{'Promedio Macro / Total':<{ancho_intencion}} | "
        f"{int(soporte.sum()):>7} | "
        f"{prec_macro_str:^13} | "
        f"{rec_macro_str:^13} | "
        f"{f1_macro_str:^13} | "
        f"{delta_macro:>8.2f}"
    )


def entrenar_y_evaluar_nlp(csv_path: str = "dataset_intenciones.csv"):
    """
    Entrena y evalúa dos algoritmos clásicos de clasificación de texto:
      1. Multinomial Naive Bayes (modelo probabilístico generativo, línea base).
      2. SVM con kernel lineal (modelo discriminativo de alto rendimiento en NLP).
    """
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"No se encontró el dataset '{csv_path}'. Colócalo en la raíz del proyecto."
        )

    df = pd.read_csv(csv_path)
    df["texto_limpio"] = df["texto_consulta"].apply(limpiar_texto)

    X_train, X_test, y_train, y_test = train_test_split(
        df["texto_limpio"],
        df["intencion"],
        test_size=0.20,
        random_state=42,
        stratify=df["intencion"],
    )

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), max_features=1500)
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)

    nb_model = MultinomialNB()
    nb_model.fit(X_train_vec, y_train)
    y_pred_nb = nb_model.predict(X_test_vec)

    svm_model = SVC(kernel="linear", C=1.0, probability=True, random_state=42)
    svm_model.fit(X_train_vec, y_train)
    y_pred_svm = svm_model.predict(X_test_vec)

    _imprimir_dos_tablas_lado_a_lado(y_test, y_pred_nb, y_pred_svm)

    joblib.dump(svm_model, MODELO_PATH)
    joblib.dump(vectorizer, VECTORIZER_PATH)
    print("\nArtefactos serializados: 'modelo_nlp_svm.joblib' y 'vectorizador_tfidf.joblib'.")
    return svm_model, vectorizer


def cargar_modelo_nlp():
    """Carga los modelos desde disco si ya existen; de lo contrario, los entrena."""
    if not os.path.exists(MODELO_PATH) or not os.path.exists(VECTORIZER_PATH):
        return entrenar_y_evaluar_nlp()
    return joblib.load(MODELO_PATH), joblib.load(VECTORIZER_PATH)


def predecir_intencion_texto_detallado(texto_usuario: str, umbral_confianza: float = 0.25):
    """
    Realiza la inferencia devolviendo un diccionario con tokens, intención,
    confianza y respuesta del runbook.
    """
    modelo, vectorizer = cargar_modelo_nlp()
    tokens = obtener_tokens_procesados(texto_usuario)
    texto_proc = " ".join(tokens)
    vec = vectorizer.transform([texto_proc])

    probabilidades = modelo.predict_proba(vec)[0]
    max_idx = int(probabilidades.argmax())
    confianza = float(probabilidades[max_idx])
    intencion_predicha = modelo.classes_[max_idx]

    if confianza < umbral_confianza:
        return {
            "tokens": tokens,
            "intencion": "desconocida",
            "confianza": confianza,
            "respuesta": (
                "No logré identificar con suficiente certeza el incidente. "
                "¿Podrías detallar más o adjuntar una captura de pantalla?"
            ),
        }

    respuesta = intenciones_runbooks[intencion_predicha]["respuesta"]
    return {
        "tokens": tokens,
        "intencion": intencion_predicha,
        "confianza": confianza,
        "respuesta": respuesta,
    }


def predecir_intencion_texto(texto_usuario: str, umbral_confianza: float = 0.25):
    """Mantiene la firma original devolviendo (intencion, confianza, respuesta)."""
    detalle = predecir_intencion_texto_detallado(texto_usuario, umbral_confianza)
    return detalle["intencion"], detalle["confianza"], detalle["respuesta"]


if __name__ == "__main__":
    entrenar_y_evaluar_nlp()