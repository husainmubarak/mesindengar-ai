
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import LogMelDataset


BASE_DIR = Path(__file__).resolve().parents[1]

MANIFEST_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "manifests"
)

MACHINE_TYPES = ["fan", "pump"]
BATCH_SIZE = 32

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def test_machine_loader(machine_type, split_name):

    print(
        f"\n=== {machine_type.upper()} "
        f"{split_name.upper()} ==="
    )

    # Menentukan lokasi manifest
    manifest_path = (
        MANIFEST_DIR
        / f"{machine_type}_{split_name}.csv"
    )

    # Membuat Dataset
    dataset = LogMelDataset(
        manifest_path=manifest_path,
        base_dir=BASE_DIR
    )

    # Membuat DataLoader
    loader = DataLoader(
        dataset=dataset,
        batch_size=BATCH_SIZE,
        shuffle=(split_name == "train"),
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    print(f"Dataset size : {len(dataset)}")
    print(f"Batch size   : {BATCH_SIZE}")
    print(f"Total batches: {len(loader)}")

    # Mengambil satu batch pertama
    batch = next(iter(loader))

    print(f"Batch shape  : {batch.shape}")
    print(f"Data type    : {batch.dtype}")
    print(f"Minimum      : {batch.min().item():.4f}")
    print(f"Maximum      : {batch.max().item():.4f}")

    # Menguji pemindahan data ke GPU
    batch_gpu = batch.to(DEVICE)

    print(f"GPU transfer : {batch_gpu.device}")


if __name__ == "__main__":

    print("Using device:", DEVICE)

    for machine_type in MACHINE_TYPES:

        test_machine_loader(machine_type, "train")
        test_machine_loader(machine_type, "validation")

    print("\n=== DATALOADER TEST COMPLETE ===")
