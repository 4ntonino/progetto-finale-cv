# Questo script addestra il modello di deep learning: la rete VGG16, già allenata
# su ImageNet, viene adattata alle nostre due classi (crepa / nessuna crepa).

import os

import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow.keras import optimizers
from tensorflow.keras.applications import VGG16
from tensorflow.keras.layers import Dense, Dropout, Flatten, Input
from tensorflow.keras.models import Sequential
from tensorflow.keras.preprocessing.image import ImageDataGenerator

from crack_utils import PATCH_SIZE

PATCH_DIR = "patches"
RESULTS_DIR = "results"
MODEL_DIR = "models"

BATCH_SIZE = 32         # Quanti ritagli la rete guarda alla volta
HEAD_EPOCHS = 10        # Fase 1: imparano solo gli strati nuovi
FINE_TUNE_EPOCHS = 10   # Fase 2: impara anche l'ultimo blocco di VGG16


# --- 1. IL MODELLO ---

def create_model():
    """Carica VGG16 senza la sua parte finale e aggiunge i nostri strati."""
    conv_base = VGG16(weights="imagenet",
                      include_top=False,  # Toglie la parte finale di ImageNet
                      input_shape=(PATCH_SIZE, PATCH_SIZE, 3))

    # Congela VGG16: per ora i suoi pesi non cambiano
    conv_base.trainable = False

    model = Sequential([
        Input(shape=(PATCH_SIZE, PATCH_SIZE, 3)),
        conv_base,
        Flatten(),                      # Mette tutti i numeri in un'unica fila
        Dense(256, activation="relu"),  # 256 neuroni che imparano le crepe
        Dropout(0.5),                   # Spegne a caso metà neuroni: meno overfitting
        Dense(1, activation="sigmoid")  # Una probabilità tra 0 e 1
    ])
    return model, conv_base


# --- 2. I DATI ---

def create_generators():
    """Crea i generatori che leggono i ritagli dalle cartelle, un gruppo alla volta."""
    # Training: divide per 255 e modifica un po' i ritagli (data augmentation)
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,      # Ruota fino a 20 gradi
        horizontal_flip=True,   # Ribalta in orizzontale
        vertical_flip=True)     # Ribalta in verticale

    # Validation: divide solo per 255, senza modifiche
    validation_datagen = ImageDataGenerator(rescale=1./255)

    train_generator = train_datagen.flow_from_directory(
        os.path.join(PATCH_DIR, "train"),
        target_size=(PATCH_SIZE, PATCH_SIZE),
        batch_size=BATCH_SIZE,
        classes=["negative", "positive"],  # negative = 0, positive = 1
        class_mode="binary")

    validation_generator = validation_datagen.flow_from_directory(
        os.path.join(PATCH_DIR, "validation"),
        target_size=(PATCH_SIZE, PATCH_SIZE),
        batch_size=BATCH_SIZE,
        classes=["negative", "positive"],
        class_mode="binary",
        shuffle=False)

    return train_generator, validation_generator


# --- 3. GRAFICO DELL'ADDESTRAMENTO ---

def plot_history(history, history_fine):
    """Disegna accuracy e loss delle due fasi, una dopo l'altra."""
    acc = history.history["accuracy"] + history_fine.history["accuracy"]
    val_acc = history.history["val_accuracy"] + history_fine.history["val_accuracy"]
    loss = history.history["loss"] + history_fine.history["loss"]
    val_loss = history.history["val_loss"] + history_fine.history["val_loss"]
    epochs = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))

    plt.subplot(1, 2, 1)
    plt.plot(epochs, acc, label="Training Accuracy")
    plt.plot(epochs, val_acc, label="Validation Accuracy")
    plt.axvline(x=HEAD_EPOCHS + 0.5, color="r", linestyle="--", label="Start Fine-Tuning")
    plt.title("Training and Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs, loss, label="Training Loss")
    plt.plot(epochs, val_loss, label="Validation Loss")
    plt.axvline(x=HEAD_EPOCHS + 0.5, color="r", linestyle="--", label="Start Fine-Tuning")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "vgg16_training.png"))
    plt.show()


# --- ESECUZIONE ---

if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    tf.keras.utils.set_random_seed(42)  # Rende i risultati più ripetibili

    train_generator, validation_generator = create_generators()
    model, conv_base = create_model()

    # --- FASE 1: imparano solo gli strati nuovi ---
    print("--- Phase 1: training the new layers ---")
    model.compile(optimizer=optimizers.RMSprop(learning_rate=1e-4),
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    history = model.fit(
        train_generator,
        epochs=HEAD_EPOCHS,
        validation_data=validation_generator,
        verbose=2)

    # --- FASE 2: fine-tuning ---
    print("--- Phase 2: fine-tuning ---")
    # Sblocca solo l'ultimo blocco di VGG16 (gli ultimi 4 strati)
    conv_base.trainable = True
    for layer in conv_base.layers[:-4]:
        layer.trainable = False

    # Passi 10 volte più piccoli, per non rovinare quello che VGG16 sa già
    model.compile(optimizer=optimizers.RMSprop(learning_rate=1e-5),
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    history_fine = model.fit(
        train_generator,
        epochs=FINE_TUNE_EPOCHS,
        validation_data=validation_generator,
        verbose=2)

    # Salva il modello e mostra il grafico
    model.save(os.path.join(MODEL_DIR, "vgg16_model.keras"))
    print("VGG16 model saved.")
    plot_history(history, history_fine)