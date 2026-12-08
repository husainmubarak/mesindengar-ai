
from pathlib import Path
import csv

import librosa
import numpy as np


# =====================================
# CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parents[1]

RAW_DIR = BASE_DIR / "data" / "raw" / "MIMII_DUE"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
MANIFEST_DIR = PROCESSED_DIR / "manifests"

MACHINE_TYPES = ["fan", "pump"]
TEST_SPLITS = ["source_test", "target_test"]

EXPECTED_TOTAL = 600
EXPECTED_NORMAL = 300
EXPECTED_ANOMALY = 300

SAMPLE_RATE = 16000
N_FFT = 1024
HOP_LENGTH = 256
N_MELS = 64
FMIN = 0
FMAX = 8000

MANIFEST_DIR.mkdir(parents=True, exist_ok=True)


# =====================================
# EXTRACT ONE TEST DATASET
# =====================================

def extract_test_split(machine_type, split_name):

    print(f"\n=== {machine_type.upper()} {split_name.upper()} ===")

    input_dir = (
        RAW_DIR
        / machine_type
        / machine_type
        / split_name
    )

    output_dir = (
        PROCESSED_DIR
        / machine_type
        / split_name
    )

    output_dir.mkdir(parents=True, exist_ok=True)

    audio_files = sorted(input_dir.glob("*.wav"))

    if len(audio_files) != EXPECTED_TOTAL:
        raise ValueError(
            f"Expected {EXPECTED_TOTAL} WAV files, "
            f"found {len(audio_files)} in {input_dir}"
        )

    print(f"Total audio: {len(audio_files)}")

    rows = []

    normal_count = 0
    anomaly_count = 0
    failed_count = 0

    for index, audio_path in enumerate(audio_files, start=1):

        try:

            # Menentukan label dari nama file
            filename_lower = audio_path.name.lower()

            if "_anomaly_" in filename_lower:
                label = "anomaly"
                anomaly_count += 1

            elif "_normal_" in filename_lower:
                label = "normal"
                normal_count += 1

            else:
                raise ValueError(
                    "Unknown label in filename"
                )

            # Membaca audio
            audio, sr = librosa.load(
                audio_path,
                sr=SAMPLE_RATE,
                mono=True
            )

            # Menghasilkan Mel Spectrogram
            mel = librosa.feature.melspectrogram(
                y=audio,
                sr=sr,
                n_fft=N_FFT,
                hop_length=HOP_LENGTH,
                n_mels=N_MELS,
                fmin=FMIN,
                fmax=FMAX
            )

            # Mengubah menjadi Log-Mel Spectrogram
            log_mel = librosa.power_to_db(
                mel,
                ref=np.max
            )

            log_mel = log_mel.astype(np.float32)

            # Validasi fitur
            if log_mel.shape != (64, 626):
                raise ValueError(
                    f"Invalid feature shape: {log_mel.shape}"
                )

            if not np.isfinite(log_mel).all():
                raise ValueError(
                    "Feature contains NaN or Infinity"
                )

            # Menyimpan fitur
            output_path = (
                output_dir
                / f"{audio_path.stem}_logmel.npy"
            )

            np.save(output_path, log_mel)

            # Menyimpan informasi ke manifest
            rows.append({
                "filename": output_path.name,
                "relative_path": output_path.relative_to(
                    BASE_DIR
                ).as_posix(),
                "machine_type": machine_type,
                "domain": split_name,
                "label": label
            })

            if index % 100 == 0:
                print(
                    f"Processed: {index}/{len(audio_files)}"
                )

        except Exception as error:

            failed_count += 1

            # Mengembalikan jumlah label jika ekstraksi gagal
            if "label" in locals():
                if label == "normal":
                    normal_count -= 1
                elif label == "anomaly":
                    anomaly_count -= 1

            print(f"Failed: {audio_path.name}")
            print(f"Reason: {error}")

    # Memastikan semua file berhasil diproses
    if failed_count > 0:
        raise RuntimeError(
            f"{failed_count} audio files failed extraction"
        )

    if normal_count != EXPECTED_NORMAL:
        raise ValueError(
            f"Expected {EXPECTED_NORMAL} normal files, "
            f"found {normal_count}"
        )

    if anomaly_count != EXPECTED_ANOMALY:
        raise ValueError(
            f"Expected {EXPECTED_ANOMALY} anomaly files, "
            f"found {anomaly_count}"
        )

    # Menyimpan manifest test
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

        fieldnames = [
            "filename",
            "relative_path",
            "machine_type",
            "domain",
            "label"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(rows)

    print("\n=== EXTRACTION SUMMARY ===")
    print(f"Total audio : {len(audio_files)}")
    print(f"Success     : {len(rows)}")
    print(f"Normal      : {normal_count}")
    print(f"Anomaly     : {anomaly_count}")
    print(f"Failed      : {failed_count}")
    print(f"Manifest    : {manifest_path}")


# =====================================
# MAIN
# =====================================

if __name__ == "__main__":

    for machine_type in MACHINE_TYPES:

        for split_name in TEST_SPLITS:

            extract_test_split(
                machine_type,
                split_name
            )

    print("\n=== ALL TEST EXTRACTION COMPLETE ===")
