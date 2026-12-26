import os
import subprocess
import zipfile

DATASET_URL = "https://github.com/yhlleo/DeepCrack.git"
REPO_DIR = "DeepCrack_repo"  # Repository of the authors of the dataset
RAW_DIR = "deepcrack"        # Original photos and masks



# --- 1. DOWNLOAD ---

def download_dataset():
    """Downloads the repository of the dataset and extracts the zip (only the first time)."""
    if os.path.isdir(RAW_DIR):
        print("Dataset already exists, skipping download.")
        return

    if not os.path.isdir(REPO_DIR):
        print("Downloading the dataset (about 70 MB)...")
        subprocess.run(["git", "clone", "--depth", "1", DATASET_URL, REPO_DIR], check=True)

    zip_path = os.path.join(REPO_DIR, "dataset", "DeepCrack.zip")
    with zipfile.ZipFile(zip_path, "r") as zip_ref:
        zip_ref.extractall(RAW_DIR)
    print("Download and extraction complete.")


# --- Main Execution ---

if __name__ == "__main__":
    download_dataset()