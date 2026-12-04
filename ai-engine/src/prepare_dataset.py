
from pathlib import Path
import csv
import numpy as np


# Lokasi utama proyek AI Engine
BASE_DIR = Path(__file__).resolve().parents[1]

# Jenis mesin yang akan diproses
MACHINE_TYPES = ["fan", "pump"]

# Konfigurasi pembagian dataset
EXPECTED_FILES = 3000
TRAIN_RATIO = 0.8
RANDOM_SEED = 42

# Folder untuk menyimpan manifest
MANIFEST_DIR = BASE_DIR / "data" / "processed" / "manifests"
MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


def prepare_machine_dataset(machine_type):
    print(f"\n=== PREPARING {machine_type.upper()} DATASET ===")

    # Folder fitur hasil ekstraksi
    feature_dir = (
        BASE_DIR
        / "data"
        / "processed"
        / machine_type
        / "train"
    )

    feature_files = sorted(
        feature_dir.glob("*_logmel.npy")
    )

    total_files = len(feature_files)

    print(f"Total files: {total_files}")

    # Pastikan jumlah file sesuai
    if total_files != EXPECTED_FILES:
        raise ValueError(
            f"{machine_type}: Expected {EXPECTED_FILES} files, "
            f"but found {total_files}"
        )

    # Acak urutan data secara konsisten
    rng = np.random.default_rng(RANDOM_SEED)
    shuffled_indices = rng.permutation(total_files)

    # Hitung jumlah data training dan validation
    train_count = int(total_files * TRAIN_RATIO)

    train_indices = shuffled_indices[:train_count]
    val_indices = shuffled_indices[train_count:]

    def save_manifest(indices, split_name):
        manifest_path = (
            MANIFEST_DIR
            / f"{machine_type}_{split_name}.csv"
        )

        with open(
            manifest_path,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "filename",
                "relative_path",
                "machine_type",
                "label"
            ])

            for index in indices:
                feature_path = feature_files[index]

                relative_path = (
                    feature_path
                    .relative_to(BASE_DIR)
                    .as_posix()
                )

                writer.writerow([
                    feature_path.name,
                    relative_path,
                    machine_type,
                    "normal"
                ])

        print(
            f"{split_name.capitalize():12}: "
            f"{len(indices)} files"
        )

        print(f"Manifest     : {manifest_path}")

    # Simpan daftar file training dan validation
    save_manifest(train_indices, "train")
    save_manifest(val_indices, "validation")


if __name__ == "__main__":
    for machine_type in MACHINE_TYPES:
        prepare_machine_dataset(machine_type)

    print("\n=== DATASET PREPARATION COMPLETE ===")
