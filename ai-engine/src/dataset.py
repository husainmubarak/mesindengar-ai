
from pathlib import Path
import csv

import numpy as np
import torch
from torch.utils.data import Dataset

DB_FLOOR = -80.0
DB_CEILING = 0.0


class LogMelDataset(Dataset):

    def __init__(self, manifest_path, base_dir, return_metadata=False):
        self.base_dir = Path(base_dir)
        self.return_metadata = return_metadata

        # Membaca manifest CSV
        with open(
            manifest_path,
            "r",
            newline="",
            encoding="utf-8"
        ) as file:

            reader = csv.DictReader(file)
            self.rows = list(reader)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        # Mengambil informasi satu file dari manifest
        row = self.rows[index]

        # Mengambil lokasi file NPY
        feature_path = self.base_dir / row["relative_path"]

        # Membaca matriks Log-Mel Spectrogram
        features = np.load(
            feature_path,
            allow_pickle=False
        )

        # Memastikan format fitur sesuai
        if features.shape != (64, 626):
            raise ValueError(
                f"Invalid feature shape: {features.shape}"
            )

        # Normalisasi fitur dari rentang [-80, 0] ke [0, 1]
        features = (
            (features - DB_FLOOR)
            / (DB_CEILING - DB_FLOOR)
        )

        # Membatasi nilai agar tetap berada dalam rentang [0, 1]
        features = np.clip(features, 0.0, 1.0)

        # Memastikan tipe data float32
        features = features.astype(np.float32, copy=False)

        # Mengubah NumPy Array menjadi PyTorch Tensor
        tensor = torch.from_numpy(features)

        # Menambahkan dimensi channel
        tensor = tensor.unsqueeze(0)

        # Jika evaluasi, sertakan label dan nama file
        if self.return_metadata:

            label = 1 if row["label"] == "anomaly" else 0

            return torch.tensor, label, row["filename"]

        # Jika training, cukup kembalikan tensor
        return tensor
