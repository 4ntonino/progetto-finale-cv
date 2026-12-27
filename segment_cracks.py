# Questo script disegna la forma delle crepe su tutte le foto del test e misura
# quanto le nostre maschere somigliano a quelle disegnate dagli autori.

import os

import cv2
import joblib
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

from crack_utils import PATCH_SIZE, clean_mask, find_dark_lines, get_window_positions, segment_crack
from evaluate import predict_svm, predict_vgg16
from prepare_data import get_photo_names

RAW_DIR = "deepcrack"
MODEL_DIR = "models"
RESULTS_DIR = "results"


# --- 1. METRICHE ---

def count_pixels(predicted_mask, true_mask):
    """Confronta due maschere, pixel per pixel."""
    predicted = predicted_mask > 127
    true = true_mask > 127
    tp = np.sum(predicted & true)    # Crepa trovata
    fp = np.sum(predicted & ~true)   # Crepa inventata
    fn = np.sum(~predicted & true)   # Crepa persa
    tn = np.sum(~predicted & ~true)  # Sfondo giusto
    return np.array([tp, fp, fn, tn])


def compute_dice(counts):
    """Dice: quanto si sovrappongono le due maschere. 0 = per niente, 1 = perfetto."""
    tp, fp, fn, tn = counts
    return 2 * tp / (2 * tp + fp + fn)


def compute_miou(counts):
    """mIoU: media tra l'IoU della crepa e l'IoU dello sfondo."""
    tp, fp, fn, tn = counts
    iou_crack = tp / (tp + fp + fn)
    iou_background = tn / (tn + fp + fn)
    return (iou_crack + iou_background) / 2


# --- 2. GRAFICO ---

def plot_photos(names, masks, dice_scores, filename):
    """Mostra foto, maschera vera e maschera trovata: una foto per riga."""
    plt.figure(figsize=(10, 2.6 * len(names)))
    position = 1
    for name in names:
        photo = cv2.imread(os.path.join(RAW_DIR, "test_img", name + ".jpg"))
        true_mask = cv2.imread(os.path.join(RAW_DIR, "test_lab", name + ".png"), cv2.IMREAD_GRAYSCALE)
        columns = [
            (cv2.cvtColor(photo, cv2.COLOR_BGR2RGB), f"Photo {name}"),
            (true_mask, "True mask"),
            (masks[name], f"Predicted mask (Dice {dice_scores[name]:.2f})"),
        ]
        for image, title in columns:
            plt.subplot(len(names), 3, position)
            plt.imshow(image, cmap="gray")
            plt.title(title)
            plt.axis("off")
            position = position + 1
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, filename))
    plt.show()


# --- ESECUZIONE ---

if __name__ == "__main__":
    print("Loading models...")
    svm_model = joblib.load(os.path.join(MODEL_DIR, "svm_model.joblib"))
    vgg16_model = tf.keras.models.load_model(os.path.join(MODEL_DIR, "vgg16_model.keras"))

    # Somma dei pixel di tutte le foto, per ogni metodo
    totals = {
        "Morphology only": np.zeros(4),
        "SVM + morphology": np.zeros(4),
        "VGG16 + morphology": np.zeros(4),
    }
    masks = {}
    dice_scores = {}

    names = get_photo_names("test_img")
    print(f"Processing {len(names)} photos...")
    for number, name in enumerate(names, start=1):
        photo = cv2.imread(os.path.join(RAW_DIR, "test_img", name + ".jpg"))
        true_mask = cv2.imread(os.path.join(RAW_DIR, "test_lab", name + ".png"), cv2.IMREAD_GRAYSCALE)

        # I due modelli classificano tutte le finestre della foto
        positions = get_window_positions(photo.shape[0], photo.shape[1])
        windows = [photo[y:y + PATCH_SIZE, x:x + PATCH_SIZE] for (x, y) in positions]
        svm_predictions, _ = predict_svm(svm_model, windows)
        vgg16_predictions, _ = predict_vgg16(vgg16_model, windows)

        # Le tre maschere da confrontare
        morphology_mask = clean_mask(find_dark_lines(photo))
        svm_mask = segment_crack(photo, positions, svm_predictions)
        vgg16_mask = segment_crack(photo, positions, vgg16_predictions)

        totals["Morphology only"] += count_pixels(morphology_mask, true_mask)
        totals["SVM + morphology"] += count_pixels(svm_mask, true_mask)
        totals["VGG16 + morphology"] += count_pixels(vgg16_mask, true_mask)

        masks[name] = vgg16_mask
        dice_scores[name] = compute_dice(count_pixels(vgg16_mask, true_mask))
        if number % 50 == 0:
            print(f"{number} photos done")

    # Risultati
    lines = ["method,dice,miou"]
    for method, counts in totals.items():
        print(f"{method}: Dice = {compute_dice(counts):.3f}, mIoU = {compute_miou(counts):.3f}")
        lines.append(f"{method},{compute_dice(counts):.3f},{compute_miou(counts):.3f}")
    with open(os.path.join(RESULTS_DIR, "segmentation_metrics.csv"), "w") as f:
        f.write("\n".join(lines))

    # Foto in ordine, dalla peggiore alla migliore
    sorted_names = sorted(names, key=dice_scores.get)
    middle = len(sorted_names) // 2
    plot_photos(sorted_names[middle:middle + 3], masks, dice_scores, "segmentation_examples.png")
    plot_photos(sorted_names[:3], masks, dice_scores, "segmentation_failures.png")