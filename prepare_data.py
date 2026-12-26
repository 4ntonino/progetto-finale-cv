# Questo script scarica le foto del dataset DeepCrack e le divide in
# training, validation e test.

import os
import random
import subprocess
import zipfile

DATASET_URL = "https://github.com/yhlleo/DeepCrack.git"
REPO_DIR = "DeepCrack_repo"  # Cartella con il repository degli autori
RAW_DIR = "deepcrack"        # Cartella con le foto originali e le maschere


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