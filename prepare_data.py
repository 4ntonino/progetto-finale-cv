# Questo script scarica le foto del dataset DeepCrack e le divide in
# training, validation e test.

import os
import random
import subprocess
import zipfile
import cv2
import matplotlib.pyplot as plt

DATASET_URL = "https://github.com/yhlleo/DeepCrack.git"
REPO_DIR = "DeepCrack_repo"  # Cartella con il repository degli autori
RAW_DIR = "deepcrack"        # Cartella con le foto originali e le maschere
PATCH_DIR = "patches"        # Cartella in cui salviamo i ritagli
RESULTS_DIR = "results"      # Cartella in cui salviamo i grafici
PATCH_SIZE = 96              # Lato dei ritagli, in pixel

# --- 1. DOWNLOAD ---

def download_dataset():
    """Scarica il dataset ed estrae lo zip (solo la prima volta)."""
    # Se le foto ci sono già, non serve fare nulla
    if os.path.isdir(RAW_DIR):
        print("Dataset already exists, skipping download.")
        return

    # Scarica il repository degli autori
    if not os.path.isdir(REPO_DIR):
        print("Downloading the dataset (about 70 MB)...")
        subprocess.run(["git", "clone", "--depth", "1", DATASET_URL, REPO_DIR], check=True)

    # Estrae le foto dallo zip
    zip_path = os.path.join(REPO_DIR, "dataset", "DeepCrack.zip")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(RAW_DIR)
    print("Download and extraction complete.")


# --- 2. DIVISIONE DELLE FOTO ---

def get_group(photo_name):
    """
    Restituisce il gruppo di una foto, cioè la foto grande da cui è stata tagliata.
    Esempio: 11289-1 e 11289-2 appartengono entrambe al gruppo 11289.
    """
    return photo_name.rsplit("-", 1)[0]


def get_photo_names(folder):
    """Restituisce i nomi delle foto di una cartella, in ordine e senza '.jpg'."""
    names = []
    for filename in sorted(os.listdir(os.path.join(RAW_DIR, folder))):
        if filename.endswith(".jpg"):
            names.append(filename[:-4])  # Toglie gli ultimi 4 caratteri: .jpg
    return names


def remove_duplicates(train_names, test_names):
    """Toglie dal training le foto che hanno un gruppo in comune con il test."""
    test_groups = set(get_group(name) for name in test_names)

    clean_names = []
    for name in train_names:
        # La foto 11158 ha un nome diverso, ma è quasi identica alla 11216 del test
        if get_group(name) not in test_groups and name != "11158":
            clean_names.append(name)
    return clean_names


def split_validation(names):
    """Sposta il 20% dei gruppi nella validation. Il resto rimane nel training."""
    # Elenco dei gruppi, senza ripetizioni e in ordine casuale
    groups = sorted(set(get_group(name) for name in names))
    random.shuffle(groups)

    # Un quinto dei gruppi (20%) va nella validation
    validation_groups = groups[:len(groups) // 5]

    train = []
    validation = []
    for name in names:
        if get_group(name) in validation_groups:
            validation.append(name)
        else:
            train.append(name)
    return train, validation


# --- 3. RITAGLI ---

def get_label(patch_mask):
    """Usa la maschera di un ritaglio per decidere la sua etichetta."""
    crack_ratio = (patch_mask > 127).mean()  # Percentuale di pixel di crepa

    if crack_ratio == 0:
        return "negative"  # Nessuna crepa
    if crack_ratio > 0.02:
        return "positive"  # Crepa ben visibile
    return None            # Pochissima crepa: caso dubbio, non lo usiamo

def cut_photo(name, source):
    """
    Taglia una foto in ritagli da 96x96 pixel.
    source indica la cartella di partenza: 'train' oppure 'test'.
    """
    image = cv2.imread(os.path.join(RAW_DIR, source + "_img", name + ".jpg"))
    mask = cv2.imread(os.path.join(RAW_DIR, source + "_lab", name + ".png"), cv2.IMREAD_GRAYSCALE)
    height, width = mask.shape

    patches = []
    for y in range(0, height - PATCH_SIZE + 1, PATCH_SIZE):
        for x in range(0, width - PATCH_SIZE + 1, PATCH_SIZE):
            # Prende lo stesso quadrato dalla foto e dalla maschera
            patch = image[y:y + PATCH_SIZE, x:x + PATCH_SIZE]
            patch_mask = mask[y:y + PATCH_SIZE, x:x + PATCH_SIZE]
            label = get_label(patch_mask)
            if label is not None:
                patches.append((f"{name}_{x}_{y}.png", patch, label))
    return patches



def create_patches(names, source, split, balance):
    """
    Taglia tutte le foto di un gruppo e salva i ritagli in due cartelle.
    split indica il gruppo: 'train', 'validation' oppure 'test'.
    Se balance è True, tiene lo stesso numero di ritagli con e senza crepa.
    """
    positives = []
    negatives = []
    for name in names:
        for filename, patch, label in cut_photo(name, source):
            if label == "positive":
                positives.append((filename, patch))
            else:
                negatives.append((filename, patch))

    # Sceglie a caso lo stesso numero di ritagli per le due classi
    if balance:
        number = min(len(positives), len(negatives))
        positives = random.sample(positives, number)
        negatives = random.sample(negatives, number)

    # Salva i ritagli
    for label, patches in [("positive", positives), ("negative", negatives)]:
        folder = os.path.join(PATCH_DIR, split, label)
        os.makedirs(folder, exist_ok=True)  # Crea la cartella, se non esiste
        for filename, patch in patches:
            cv2.imwrite(os.path.join(folder, filename), patch)

    print(f"{split}: {len(positives)} positive, {len(negatives)} negative")


    # --- 4. ESEMPI ---

def show_examples():
    """Mostra 5 ritagli con crepa e 5 senza, presi a caso dal training."""
    random.seed(3)  # Fissa gli esempi mostrati
    os.makedirs(RESULTS_DIR, exist_ok=True)

    plt.figure(figsize=(10, 4.5))
    position = 1
    for label in ["positive", "negative"]:
        folder = os.path.join(PATCH_DIR, "train", label)
        filenames = random.sample(sorted(os.listdir(folder)), 5)
        for filename in filenames:
            image = cv2.imread(os.path.join(folder, filename))
            plt.subplot(2, 5, position)  # 2 righe, 5 colonne
            plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
            plt.title(label)
            plt.axis("off")
            position = position + 1

    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, "patch_examples.png"))
    plt.show()

# --- ESECUZIONE ---

if __name__ == "__main__":
    random.seed(42)  # Rende la divisione casuale uguale a ogni esecuzione

    download_dataset()

    # Divide le foto nei tre gruppi
    train_names = get_photo_names("train_img")
    test_names = get_photo_names("test_img")
    clean_names = remove_duplicates(train_names, test_names)
    train, validation = split_validation(clean_names)

    print("Train photos:", len(train))
    print("Validation photos:", len(validation))
    print("Test photos:", len(test_names))


    # Crea i ritagli dei tre gruppi
    if os.path.isdir(PATCH_DIR):
        print("Patches already exist, skipping.")
    else:
        create_patches(train, "train", "train", balance=True)
        create_patches(validation, "train", "validation", balance=True)
        create_patches(test_names, "test", "test", balance=False)
        
    show_examples()