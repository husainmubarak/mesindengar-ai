
from pathlib import Path
import csv
import numpy as np


# Lokasi utama proyek
BASE_DIR = Path(__file__).resolve().parents[1]

# Folder penyimpanan manifest
MANIFEST_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "manifests"
)

MACHINE_TYPES = ["fan", "pump"]

EXPECTED_TRAIN = 2400
EXPECTED_VALIDATION = 600


def read_manifest(manifest_path):
    """Membaca file CSV dan mengembalikan daftar baris."""

    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Manifest not found: {manifest_path}"
        )

    with open(
        manifest_path,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)
        rows = list(reader)

    return rows


def validate_machine(machine_type):
    print(f"\n=== VALIDATING {machine_type.upper()} ===")

    # Membaca manifest training dan validation
    train_path = (
        MANIFEST_DIR / f"{machine_type}_train.csv"
    )

    val_path = (
        MANIFEST_DIR / f"{machine_type}_validation.csv"
    )

    train_rows = read_manifest(train_path)
    val_rows = read_manifest(val_path)

    print(f"Training files   : {len(train_rows)}")
    print(f"Validation files : {len(val_rows)}")

    # Mengambil seluruh relative path
    train_paths = [
        row["relative_path"] for row in train_rows
    ]

    val_paths = [
        row["relative_path"] for row in val_rows
    ]

    # Memastikan tidak ada file yang terduplikasi
    train_duplicates = (
        len(train_paths) - len(set(train_paths))
    )

    val_duplicates = (
        len(val_paths) - len(set(val_paths))
    )

    # Memastikan tidak ada file yang masuk ke dua kelompok
    overlap = set(train_paths) & set(val_paths)

    # Memeriksa keberadaan seluruh file
    all_paths = train_paths + val_paths

    missing_files = [
        path
        for path in all_paths
        if not (BASE_DIR / path).is_file()
    ]

    # Memeriksa satu contoh fitur
    if train_rows:
        sample_path = BASE_DIR / train_rows[0]["relative_path"]
        sample_features = np.load(sample_path)

        sample_shape = sample_features.shape
        sample_dtype = sample_features.dtype

    else:
        sample_shape = None
        sample_dtype = None

    print(f"Training duplicates   : {train_duplicates}")
    print(f"Validation duplicates : {val_duplicates}")
    print(f"Overlapping files     : {len(overlap)}")
    print(f"Missing files         : {len(missing_files)}")
    print(f"Sample shape          : {sample_shape}")
    print(f"Sample data type      : {sample_dtype}")

    # Menentukan status validasi
    is_valid = (
        len(train_rows) == EXPECTED_TRAIN
        and len(val_rows) == EXPECTED_VALIDATION
        and train_duplicates == 0
        and val_duplicates == 0
        and len(overlap) == 0
        and len(missing_files) == 0
        and sample_shape == (64, 626)
        and sample_dtype == np.float32
    )

    if is_valid:
        print(f"STATUS: {machine_type.upper()} VALID")
    else:
        print(f"STATUS: {machine_type.upper()} CHECK REQUIRED")

        if missing_files:
            print("First missing file:", missing_files[0])


if __name__ == "__main__":
    for machine_type in MACHINE_TYPES:
        validate_machine(machine_type)

    print("\n=== MANIFEST VALIDATION COMPLETE ===")
