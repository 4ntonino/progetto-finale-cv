# Questo script addestra il modello classico: una SVM che usa le feature HOG e LBP.

# Questo script addestra il modello classico: una SVM che usa le feature HOG e LBP.

import os

import cv2
import joblib
import numpy as np
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from crack_utils import extract_features, extract_hog_features, extract_lbp_features, preprocess_image
from prepare_data import get_group

PATCH_DIR = "patches"
RESULTS_DIR = "results"
MODEL_DIR = "models"


# --- 1. CARICAMENTO DEI RITAGLI ---

def load_patches(split):
    """
    Carica i ritagli di un gruppo ('train', 'validation' oppure 'test').
    Restituisce le immagini, le etichette (1 = crepa, 0 = nessuna crepa)
    e la foto grande da cui viene ogni ritaglio.
    """
    images = []
    labels = []
    groups = []
    for folder_name, label in [("positive", 1), ("negative", 0)]:
        folder = os.path.join(PATCH_DIR, split, folder_name)
        for filename in sorted(os.listdir(folder)):
            if filename.endswith(".png"):
                images.append(cv2.imread(os.path.join(folder, filename)))
                labels.append(label)
                # Il nome del file è <foto>_<x>_<y>.png
                photo_name = filename.rsplit("_", 2)[0]
                groups.append(get_group(photo_name))
    return images, np.array(labels), groups


# --- 2. ESPERIMENTO: QUALI FEATURE FUNZIONANO MEGLIO? ---

def compare_features(train_images, y_train, validation_images, y_validation):
    """Confronta HOG, LBP e i due insieme, con e senza equalizzazione."""
    print("--- Experiment ---")
    lines = ["equalization,features,validation_accuracy"]

    for equalize in [True, False]:
        # Preprocessing di tutti i ritagli
        train_gray = [preprocess_image(image, equalize) for image in train_images]
        validation_gray = [preprocess_image(image, equalize) for image in validation_images]

        # Calcola HOG e LBP separatamente
        train_hog = np.array([extract_hog_features(gray) for gray in train_gray])
        train_lbp = np.array([extract_lbp_features(gray) for gray in train_gray])
        validation_hog = np.array([extract_hog_features(gray) for gray in validation_gray])
        validation_lbp = np.array([extract_lbp_features(gray) for gray in validation_gray])

        # Le tre prove: solo HOG, solo LBP, tutti e due
        experiments = [
            ("HOG", train_hog, validation_hog),
            ("LBP", train_lbp, validation_lbp),
            ("HOG+LBP", np.hstack([train_hog, train_lbp]), np.hstack([validation_hog, validation_lbp])),
        ]
        for name, X_train, X_validation in experiments:
            model = make_pipeline(StandardScaler(), SVC())
            model.fit(X_train, y_train)
            accuracy = accuracy_score(y_validation, model.predict(X_validation))
            print(f"Equalization: {equalize}, features: {name}, accuracy: {accuracy:.3f}")
            lines.append(f"{equalize},{name},{accuracy:.3f}")

    # Salva la tabella dei risultati
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "svm_experiment.csv"), "w") as f:
        f.write("\n".join(lines))


# --- ESECUZIONE ---

if __name__ == "__main__":
    print("Loading patches...")
    train_images, y_train, train_groups = load_patches("train")
    validation_images, y_validation, _ = load_patches("validation")

    compare_features(train_images, y_train, validation_images, y_validation)

    print("Extracting features...")
    X_train = np.array([extract_features(image) for image in train_images])
    X_validation = np.array([extract_features(image) for image in validation_images])

    # --- 3. RICERCA DEI PARAMETRI MIGLIORI ---
    print("Searching the best parameters...")
    param_grid = {
        "svc__C": [0.1, 1, 10],            # Quanto punire gli errori
        "svc__kernel": ["linear", "rbf"]   # Confine dritto oppure curvo
    }
    model = make_pipeline(StandardScaler(), SVC())
    # GroupKFold tiene insieme i ritagli della stessa foto
    grid_search = GridSearchCV(model, param_grid, cv=GroupKFold(n_splits=3))
    grid_search.fit(X_train, y_train, groups=train_groups)
    best_svm = grid_search.best_estimator_
    print("Best parameters:", grid_search.best_params_)

    train_accuracy = accuracy_score(y_train, best_svm.predict(X_train))
    validation_accuracy = accuracy_score(y_validation, best_svm.predict(X_validation))
    print(f"Training accuracy: {train_accuracy:.3f}")
    print(f"Validation accuracy: {validation_accuracy:.3f}")

    # --- 4. SALVATAGGIO DEL MODELLO ---
    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(best_svm, os.path.join(MODEL_DIR, "svm_model.joblib"))
    print("SVM model saved.")