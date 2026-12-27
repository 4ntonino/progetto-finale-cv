# Questo script confronta i due modelli sul test set, cioè su foto mai viste.

import os

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import tensorflow as tf
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from crack_utils import extract_features
from train_svm import load_patches

MODEL_DIR = "models"
RESULTS_DIR = "results"


# --- 1. PREVISIONI ---

def predict_svm(model, images):
    """Restituisce le risposte della SVM (1 = crepa) e i suoi punteggi."""
    features = np.array([extract_features(image) for image in images])
    # Il punteggio è la distanza dal confine: sopra 0 significa crepa
    scores = model.decision_function(features)
    predictions = (scores > 0).astype(int)
    return predictions, scores


def predict_vgg16(model, images):
    """Restituisce le risposte di VGG16 (1 = crepa) e le sue probabilità."""
    # OpenCV legge in BGR, ma la rete è stata allenata con immagini RGB
    rgb_images = np.array([cv2.cvtColor(image, cv2.COLOR_BGR2RGB) for image in images])
    probabilities = model.predict(rgb_images / 255.0, batch_size=32, verbose=0).flatten()
    predictions = (probabilities > 0.5).astype(int)
    return predictions, probabilities


# --- 2. METRICHE ---

def print_metrics(name, y_true, y_pred):
    """Mostra le metriche di un modello e restituisce una riga per la tabella."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred)
    recall = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)

    print(f"--- {name} ---")
    print(f"Cracks found: {tp}, missed cracks: {fn}, false alarms: {fp}")
    print(f"Accuracy: {accuracy:.3f}, precision: {precision:.3f}, recall: {recall:.3f}, F1: {f1:.3f}")
    return f"{name},{accuracy:.3f},{precision:.3f},{recall:.3f},{f1:.3f}"

# --- 3. GRAFICI ---

def plot_confusion_matrices(y_true, svm_pred, vgg16_pred):
    """Disegna le matrici di confusione dei due modelli, una accanto all'altra."""
    class_names = ["No crack", "Crack"]
    plt.figure(figsize=(12, 5))
    for position, name, y_pred in [(1, "HOG+LBP+SVM", svm_pred), (2, "VGG16", vgg16_pred)]:
        plt.subplot(1, 2, position)
        sns.heatmap(confusion_matrix(y_true, y_pred), annot=True, fmt="d", cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names)
        plt.title(f"Confusion Matrix - {name}")
        plt.ylabel("True Label")
        plt.xlabel("Predicted Label")
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "confusion_matrices.png"))
    plt.show()


def plot_roc_curves(y_true, svm_scores, vgg16_scores):
    """Disegna le curve ROC: mostrano cosa succede cambiando la soglia."""
    plt.figure(figsize=(7, 6))
    for name, scores in [("HOG+LBP+SVM", svm_scores), ("VGG16", vgg16_scores)]:
        fpr, tpr, _ = roc_curve(y_true, scores)
        auc = roc_auc_score(y_true, scores)  # Area sotto la curva: 1 è perfetto
        plt.plot(fpr, tpr, lw=2, label=f"{name} (area = {auc:.3f})")
    plt.plot([0, 1], [0, 1], color="gray", linestyle="--", label="Random")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curves")
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "roc_curves.png"))
    plt.show()


# --- 4. ANALISI DEGLI ERRORI ---

def plot_errors(images, y_true, y_pred, probabilities):
    """Mostra gli errori più gravi di VGG16: sbagliati, ma con molta sicurezza."""
    # Ordina i ritagli dalla probabilità più bassa alla più alta
    order = np.argsort(probabilities)

    # Crepe perse con la probabilità più bassa
    missed = [i for i in order if y_true[i] == 1 and y_pred[i] == 0][:6]
    # Falsi allarmi con la probabilità più alta
    false_alarms = [i for i in order[::-1] if y_true[i] == 0 and y_pred[i] == 1][:6]

    plt.figure(figsize=(12, 4.8))
    position = 1
    for title, indexes in [("Missed crack", missed), ("False alarm", false_alarms)]:
        for i in indexes:
            plt.subplot(2, 6, position)
            plt.imshow(cv2.cvtColor(images[i], cv2.COLOR_BGR2RGB))
            plt.title(f"{title}\n(prob. {probabilities[i]:.2f})", fontsize=10)
            plt.axis("off")
            position = position + 1
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "vgg16_errors.png"))
    plt.show()
# --- ESECUZIONE ---

if __name__ == "__main__":
    print("Loading test patches and models...")
    images, y_true, _ = load_patches("test")
    svm_model = joblib.load(os.path.join(MODEL_DIR, "svm_model.joblib"))
    vgg16_model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "vgg16_model.keras"))

    svm_pred, svm_scores = predict_svm(svm_model, images)
    vgg16_pred, vgg16_scores = predict_vgg16(vgg16_model, images)

    # Il "modello" più pigro possibile: risponde sempre "nessuna crepa"
    print(f"Accuracy if we always say 'no crack': {(y_true == 0).mean():.3f}")

    lines = ["model,accuracy,precision,recall,f1"]
    lines.append(print_metrics("HOG+LBP+SVM", y_true, svm_pred))
    lines.append(print_metrics("VGG16", y_true, vgg16_pred))

    # Salva la tabella dei risultati
    with open(os.path.join(RESULTS_DIR, "classification_metrics.csv"), "w") as f:
        f.write("\n".join(lines))
        # Grafici
    plot_confusion_matrices(y_true, svm_pred, vgg16_pred)
    plot_roc_curves(y_true, svm_scores, vgg16_scores)
    plot_errors(images, y_true, vgg16_pred, vgg16_scores)