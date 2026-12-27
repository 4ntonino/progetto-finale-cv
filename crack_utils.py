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



# --- 3. FORMA DELLA CREPA ---

def find_dark_lines(image):
    """
    Trova le zone scure e sottili di una foto.
    Il black-hat le mette in evidenza, Otsu le trasforma in bianco e nero.
    """
    gray = preprocess_image(image)
    # Il kernel deve essere più grande della larghezza delle crepe
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
    black_hat = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    _, binary = cv2.threshold(black_hat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return binary



def get_window_positions(height, width):
    """
    Restituisce gli angoli (x, y) delle finestre che coprono tutta la foto.
    L'ultima riga e l'ultima colonna vengono spostate indietro, per coprire i bordi.
    """
    xs = list(range(0, width - PATCH_SIZE + 1, PATCH_SIZE))
    ys = list(range(0, height - PATCH_SIZE + 1, PATCH_SIZE))
    if xs[-1] != width - PATCH_SIZE:
        xs.append(width - PATCH_SIZE)
    if ys[-1] != height - PATCH_SIZE:
        ys.append(height - PATCH_SIZE)
    return [(x, y) for y in ys for x in xs]


def clean_mask(mask):
    """Toglie il rumore da una maschera in bianco e nero."""
    small_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    big_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    opening = cv2.morphologyEx(mask, cv2.MORPH_OPEN, small_kernel)     # Toglie i puntini
    closing = cv2.morphologyEx(opening, cv2.MORPH_CLOSE, big_kernel)   # Chiude i piccoli buchi

    # Tiene solo gli oggetti abbastanza lunghi da essere una crepa
    cleaned = np.zeros_like(mask)
    contours, _ = cv2.findContours(closing, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if max(w, h) > 50:
            cv2.drawContours(cleaned, [contour], -1, 255, -1)
    # drawContours riempie anche i buchi: teniamo solo i pixel originali
    return cv2.bitwise_and(cleaned, closing)


def segment_crack(image, positions, predictions):
    """
    Unisce modello e morfologia: tiene le linee scure solo nelle finestre
    in cui il modello ha trovato una crepa (previsione = 1).
    """
    dark_lines = find_dark_lines(image)
    mask = np.zeros_like(dark_lines)
    for (x, y), prediction in zip(positions, predictions):
        if prediction == 1:
            mask[y:y + PATCH_SIZE, x:x + PATCH_SIZE] = dark_lines[y:y + PATCH_SIZE, x:x + PATCH_SIZE]
    return clean_mask(mask)