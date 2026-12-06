
from pathlib import Path
import csv

import numpy as np
import torch
from torch.utils.data import Dataset


class LogMelDataset(Dataset):

    def __init__(self, manifest_path, base_dir):
        self.base_dir = Path(base_dir)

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

        if features.dtype != np.float32:
            features = features.astype(np.float32)

        # Mengubah NumPy Array menjadi PyTorch Tensor
        tensor = torch.from_numpy(features)

        # Menambahkan dimensi channel
        tensor = tensor.unsqueeze(0)

        return tensor
