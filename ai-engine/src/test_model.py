
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from dataset import LogMelDataset
from model import ConvAutoencoder


BASE_DIR = Path(__file__).resolve().parents[1]

MANIFEST_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "manifests"
)

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


def test_model(machine_type):

    print(f"\n=== TESTING {machine_type.upper()} MODEL ===")

    # Mengambil manifest training
    manifest_path = (
        MANIFEST_DIR
        / f"{machine_type}_train.csv"
    )

    # Membuat dataset
    dataset = LogMelDataset(
        manifest_path=manifest_path,
        base_dir=BASE_DIR
    )

    # Menggunakan batch kecil untuk pengujian
    loader = DataLoader(
        dataset,
        batch_size=2,
        shuffle=False,
        num_workers=0
    )

    # Mengambil satu batch
    batch = next(iter(loader)).to(DEVICE)

    # Membuat model
    model = ConvAutoencoder().to(DEVICE)

    # Pengujian tanpa menghitung gradient
    with torch.no_grad():

        reconstructed = model(batch)

    # Menghitung jumlah parameter model
    parameter_count = sum(
        parameter.numel()
        for parameter in model.parameters()
    )

    print(f"Device            : {DEVICE}")
    print(f"Input shape       : {batch.shape}")
    print(f"Output shape      : {reconstructed.shape}")
    print(f"Input minimum     : {batch.min().item():.4f}")
    print(f"Input maximum     : {batch.max().item():.4f}")
    print(f"Output minimum    : {reconstructed.min().item():.4f}")
    print(f"Output maximum    : {reconstructed.max().item():.4f}")
    print(f"Model parameters  : {parameter_count:,}")

    # Memastikan dimensi input dan output sama
    assert batch.shape == reconstructed.shape, (
        "Input and output shapes do not match!"
    )

    print("STATUS: MODEL TEST PASSED")


if __name__ == "__main__":

    test_model("fan")
    test_model("pump")

    print("\n=== MODEL TEST COMPLETE ===")
