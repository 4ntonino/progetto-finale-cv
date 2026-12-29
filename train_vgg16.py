# VGG16 già allenata su ImageNet, la adatto a crepa / non crepa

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

BATCH_SIZE = 32
HEAD_EPOCHS = 10  # fase 1
FINE_TUNE_EPOCHS = 10  # fase 2


def create_model():
    conv_base = VGG16(weights="imagenet",
                      include_top=False,  # senza la parte delle 1000 classi
                      input_shape=(PATCH_SIZE, PATCH_SIZE, 3))

    # per ora VGG16 resta bloccata
    conv_base.trainable = False

    model = Sequential([
        Input(shape=(PATCH_SIZE, PATCH_SIZE, 3)),
        conv_base,
        Flatten(),
        Dense(256, activation="relu"),
        Dropout(0.5),  # contro l'overfitting
        Dense(1, activation="sigmoid")  # probabilità che ci sia una crepa
    ])
    return model, conv_base


def create_generators():
    # data augmentation solo sul training
    # flip anche in verticale, tanto una crepa non ha un sopra e un sotto
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        horizontal_flip=True,
        vertical_flip=True)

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


def plot_history(history, history_fine):
    # attacco le epoche delle due fasi in un grafico solo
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


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(MODEL_DIR, exist_ok=True)
    tf.keras.utils.set_random_seed(42)

    train_generator, validation_generator = create_generators()
    model, conv_base = create_model()

    # fase 1: alleno solo gli strati che ho aggiunto
    print("--- Phase 1: training the new layers ---")
    model.compile(optimizer=optimizers.RMSprop(learning_rate=1e-4),
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    history = model.fit(
        train_generator,
        epochs=HEAD_EPOCHS,
        validation_data=validation_generator,
        verbose=2)

    print("--- Phase 2: fine-tuning ---")
    # fase 2: sblocco solo gli ultimi 4 strati di VGG16 (blocco 5)
    conv_base.trainable = True
    for layer in conv_base.layers[:-4]:
        layer.trainable = False

    # va ricompilato, con learning rate più basso per non rovinare i pesi di VGG16
    model.compile(optimizer=optimizers.RMSprop(learning_rate=1e-5),
                  loss="binary_crossentropy",
                  metrics=["accuracy"])
    history_fine = model.fit(
        train_generator,
        epochs=FINE_TUNE_EPOCHS,
        validation_data=validation_generator,
        verbose=2)

    model.save(os.path.join(MODEL_DIR, "vgg16_model.keras"))
    print("VGG16 model saved.")
    plot_history(history, history_fine)