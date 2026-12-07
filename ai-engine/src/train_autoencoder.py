
from pathlib import Path
import csv

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import LogMelDataset
from model import ConvAutoencoder


# =====================================
# CONFIGURATION
# =====================================

BASE_DIR = Path(__file__).resolve().parents[1]

MANIFEST_DIR = (
    BASE_DIR
    / "data"
    / "processed"
    / "manifests"
)

MODEL_DIR = BASE_DIR / "models"
EXPERIMENT_DIR = BASE_DIR / "experiments"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

MACHINE_TYPES = ["fan", "pump"]

BATCH_SIZE = 32
EPOCHS = 50
LEARNING_RATE = 0.001
PATIENCE = 8

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

torch.manual_seed(42)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)


# =====================================
# CREATE DATALOADER
# =====================================

def create_loader(machine_type, split_name):

    manifest_path = (
        MANIFEST_DIR
        / f"{machine_type}_{split_name}.csv"
    )

    dataset = LogMelDataset(
        manifest_path=manifest_path,
        base_dir=BASE_DIR
    )

    loader = DataLoader(
        dataset=dataset,
        batch_size=BATCH_SIZE,
        shuffle=(split_name == "train"),
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    return loader


# =====================================
# TRAIN ONE MACHINE MODEL
# =====================================

def train_machine(machine_type):

    print("\n" + "=" * 50)
    print(f"TRAINING {machine_type.upper()} AUTOENCODER")
    print("=" * 50)

    # Membuat DataLoader
    train_loader = create_loader(
        machine_type,
        "train"
    )

    val_loader = create_loader(
        machine_type,
        "validation"
    )

    # Membuat model
    model = ConvAutoencoder().to(DEVICE)

    # Loss function
    criterion = nn.MSELoss()

    # Optimizer
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    # Early stopping variables
    best_val_loss = float("inf")
    best_epoch = 0
    epochs_without_improvement = 0

    # Menentukan lokasi penyimpanan model
    model_path = (
        MODEL_DIR
        / f"{machine_type}_autoencoder.pth"
    )

    history = []

    # =====================================
    # EPOCH LOOP
    # =====================================

    for epoch in range(1, EPOCHS + 1):

        # ---------------------------------
        # TRAINING
        # ---------------------------------

        model.train()

        train_loss_total = 0.0
        train_sample_count = 0

        for batch in train_loader:

            batch = batch.to(
                DEVICE,
                non_blocking=True
            )

            # Menghapus gradient sebelumnya
            optimizer.zero_grad(set_to_none=True)

            # Forward pass
            reconstructed = model(batch)

            # Menghitung reconstruction loss
            loss = criterion(reconstructed, batch)

            # Backpropagation
            loss.backward()

            # Memperbarui parameter model
            optimizer.step()

            # Mengumpulkan nilai loss
            batch_size = batch.size(0)

            train_loss_total += (
                loss.item() * batch_size
            )

            train_sample_count += batch_size

        average_train_loss = (
            train_loss_total / train_sample_count
        )

        # ---------------------------------
        # VALIDATION
        # ---------------------------------

        model.eval()

        val_loss_total = 0.0
        val_sample_count = 0

        with torch.no_grad():

            for batch in val_loader:

                batch = batch.to(
                    DEVICE,
                    non_blocking=True
                )

                reconstructed = model(batch)

                loss = criterion(
                    reconstructed,
                    batch
                )

                batch_size = batch.size(0)

                val_loss_total += (
                    loss.item() * batch_size
                )

                val_sample_count += batch_size

        average_val_loss = (
            val_loss_total / val_sample_count
        )

        # ---------------------------------
        # PRINT EPOCH RESULT
        # ---------------------------------

        print(
            f"Epoch [{epoch:02d}/{EPOCHS}] "
            f"Train Loss: {average_train_loss:.6f} "
            f"Val Loss: {average_val_loss:.6f}"
        )

        history.append({
            "epoch": epoch,
            "train_loss": average_train_loss,
            "val_loss": average_val_loss
        })

        # ---------------------------------
        # EARLY STOPPING
        # ---------------------------------

        if average_val_loss < best_val_loss:

            best_val_loss = average_val_loss
            best_epoch = epoch
            epochs_without_improvement = 0

            # Menyimpan model terbaik
            torch.save(
                {
                    "machine_type": machine_type,
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": average_val_loss,
                    "config": {
                        "batch_size": BATCH_SIZE,
                        "learning_rate": LEARNING_RATE,
                        "epochs": EPOCHS,
                        "patience": PATIENCE
                    }
                },
                model_path
            )

            print("  -> Best model saved!")

        else:

            epochs_without_improvement += 1

            print(
                "  -> No improvement: "
                f"{epochs_without_improvement}/{PATIENCE}"
            )

        # Berhenti jika tidak ada perbaikan
        if epochs_without_improvement >= PATIENCE:

            print("\nEarly stopping triggered.")
            break

    # =====================================
    # SAVE TRAINING HISTORY
    # =====================================

    history_path = (
        EXPERIMENT_DIR
        / f"{machine_type}_training_history.csv"
    )

    with open(
        history_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.DictWriter(
            file,
            fieldnames=[
                "epoch",
                "train_loss",
                "val_loss"
            ]
        )

        writer.writeheader()
        writer.writerows(history)

    # =====================================
    # TRAINING SUMMARY
    # =====================================

    print("\n=== TRAINING SUMMARY ===")
    print(f"Machine       : {machine_type}")
    print(f"Best epoch    : {best_epoch}")
    print(f"Best val loss : {best_val_loss:.6f}")
    print(f"Model saved   : {model_path}")
    print(f"History saved : {history_path}")


# =====================================
# MAIN
# =====================================

if __name__ == "__main__":

    print("Device:", DEVICE)

    for machine_type in MACHINE_TYPES:

        train_machine(machine_type)

    print("\n=== ALL TRAINING COMPLETE ===")
