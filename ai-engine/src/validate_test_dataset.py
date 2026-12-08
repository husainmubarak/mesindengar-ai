
from pathlib import Path
import csv
from collections import Counter

import numpy as np


BASE_DIR = Path(__file__).resolve().parents[1]

MANIFEST_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "manifests"
)

MACHINE_TYPES = ["fan", "pump"]
TEST_SPLITS = ["source_test", "target_test"]

EXPECTED_TOTAL = 600
EXPECTED_LABELS = {
    "normal": 300,
    "anomaly": 300
}


def read_manifest(path):

    with open(
        path,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)
        return list(reader)


def validate_test_split(machine_type, split_name):

    print(f"\n=== {machine_type.upper()} {split_name.upper()} ===")

    manifest_path = (
        MANIFEST_DIR
        / f"{machine_type}_{split_name}.csv"
    )

    if not manifest_path.is_file():
        print("STATUS: MANIFEST NOT FOUND")
        return False, set()

    rows = read_manifest(manifest_path)

    paths = [
        row["relative_path"]
        for row in rows
    ]

    labels = Counter(
        row["label"]
        for row in rows
    )

    duplicates = len(paths) - len(set(paths))

    missing_files = []
    invalid_features = []

    # Memeriksa seluruh file fitur
    for relative_path in paths:

        feature_path = BASE_DIR / relative_path

        if not feature_path.is_file():
            missing_files.append(relative_path)
            continue

        try:
            features = np.load(
                feature_path,
                allow_pickle=False
            )

            if (
                features.shape != (64, 626)
                or features.dtype != np.float32
                or not np.isfinite(features).all()
            ):
                invalid_features.append(relative_path)

        except Exception:
            invalid_features.append(relative_path)

    # Memeriksa informasi manifest
    invalid_metadata = any(
        row["machine_type"] != machine_type
        or row["domain"] != split_name
        or row["label"] not in EXPECTED_LABELS
        for row in rows
    )

    print(f"Total files       : {len(rows)}")
    print(f"Normal            : {labels['normal']}")
    print(f"Anomaly           : {labels['anomaly']}")
    print(f"Duplicates        : {duplicates}")
    print(f"Missing files     : {len(missing_files)}")
    print(f"Invalid features  : {len(invalid_features)}")
    print(f"Invalid metadata  : {invalid_metadata}")

    is_valid = (
        len(rows) == EXPECTED_TOTAL
        and dict(labels) == EXPECTED_LABELS
        and duplicates == 0
        and len(missing_files) == 0
        and len(invalid_features) == 0
        and not invalid_metadata
    )

    if is_valid:
        print("STATUS: VALID")
    else:
        print("STATUS: CHECK REQUIRED")

    return is_valid, set(paths)


def read_existing_paths(path):

    if not path.is_file():
        raise FileNotFoundError(path)

    rows = read_manifest(path)

    return {
        row["relative_path"]
        for row in rows
    }


if __name__ == "__main__":

    all_valid = True

    for machine_type in MACHINE_TYPES:

        # Mengumpulkan path seluruh data test
        test_path_sets = []

        for split_name in TEST_SPLITS:

            is_valid, paths = validate_test_split(
                machine_type,
                split_name
            )

            all_valid = all_valid and is_valid
            test_path_sets.append(paths)

        # Memastikan source dan target tidak overlap
        if len(test_path_sets) == 2:

            test_overlap = (
                test_path_sets[0] & test_path_sets[1]
            )

            print(
                f"\n{machine_type.upper()} "
                f"source-target overlap: {len(test_overlap)}"
            )

            if test_overlap:
                all_valid = False

        # Memastikan test tidak bercampur dengan train/validation
        training_paths = read_existing_paths(
            MANIFEST_DIR / f"{machine_type}_train.csv"
        )

        validation_paths = read_existing_paths(
            MANIFEST_DIR / f"{machine_type}_validation.csv"
        )

        existing_test_paths = set.union(
            *test_path_sets
        )

        train_overlap = existing_test_paths & training_paths
        val_overlap = existing_test_paths & validation_paths

        print(
            f"{machine_type.upper()} test-train overlap: "
            f"{len(train_overlap)}"
        )

        print(
            f"{machine_type.upper()} test-validation overlap: "
            f"{len(val_overlap)}"
        )

        if train_overlap or val_overlap:
            all_valid = False

    print("\n=== FINAL TEST VALIDATION ===")

    if all_valid:
        print("STATUS: ALL TEST DATA VALID")
    else:
        print("STATUS: CHECK REQUIRED")
