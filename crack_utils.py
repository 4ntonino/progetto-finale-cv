# Funzioni comuni, usate da tutti gli script del progetto.

import cv2
import numpy as np

PATCH_SIZE = 96  # Lato dei ritagli, in pixel


# --- 1. PREPROCESSING ---

def preprocess_image(image, equalize=False):
    """
    Prepara un'immagine a colori per i metodi classici:
    la trasforma in scala di grigi e toglie il rumore con il filtro mediano.
    Se equalize è True, aumenta anche il contrasto (serve solo per l'esperimento).
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    denoised = cv2.medianBlur(gray, 5)
    if equalize:
        return cv2.equalizeHist(denoised)
    return denoised



# --- 2. CARATTERISTICHE (FEATURE) ---

def extract_hog_features(gray):
    """Calcola il descrittore HOG di un ritaglio: descrive i bordi e la forma."""
    winSize = (PATCH_SIZE, PATCH_SIZE)  # Dimensione del ritaglio
    cellSize = (16, 16)                 # Celle da 16x16 pixel
    blockSize = (32, 32)                # Blocchi da 2x2 celle
    blockStride = (16, 16)              # Il blocco si sposta di una cella alla volta
    nbins = 9                           # 9 direzioni possibili
    hog = cv2.HOGDescriptor(winSize, blockSize, blockStride, cellSize, nbins)
    return hog.compute(gray).flatten()



def extract_lbp_features(gray):
    """
    Calcola l'istogramma dei codici LBP di un ritaglio: descrive la trama.
    Ogni pixel viene confrontato con i suoi 8 vicini: 1 se il vicino è più
    chiaro o uguale, 0 se è più scuro. Gli 8 bit formano un codice da 0 a 255.
    """
    # Spostiamo l'intera immagine invece di usare due cicli: è molto più veloce
    center = gray[1:-1, 1:-1]
    code = np.zeros_like(center)
    code |= (gray[0:-2, 0:-2] >= center).astype(np.uint8) << 7  # In alto a sinistra
    code |= (gray[0:-2, 1:-1] >= center).astype(np.uint8) << 6  # In alto
    code |= (gray[0:-2, 2:] >= center).astype(np.uint8) << 5    # In alto a destra
    code |= (gray[1:-1, 2:] >= center).astype(np.uint8) << 4    # A destra
    code |= (gray[2:, 2:] >= center).astype(np.uint8) << 3      # In basso a destra
    code |= (gray[2:, 1:-1] >= center).astype(np.uint8) << 2    # In basso
    code |= (gray[2:, 0:-2] >= center).astype(np.uint8) << 1    # In basso a sinistra
    code |= (gray[1:-1, 0:-2] >= center).astype(np.uint8) << 0  # A sinistra

    # Conta quante volte compare ogni codice
    histogram, _ = np.histogram(code.ravel(), bins=256, range=(0, 256))
    return histogram / code.size  # Percentuali, invece di conteggi


def extract_features(patch):
    """Restituisce un'unica lista di numeri per un ritaglio: HOG seguito da LBP."""
    gray = preprocess_image(patch)
    hog_features = extract_hog_features(gray)
    lbp_features = extract_lbp_features(gray)
    return np.concatenate([hog_features, lbp_features])