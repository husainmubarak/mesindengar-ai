
from pathlib import Path
import csv

import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parents[1]

EXPERIMENT_DIR = BASE_DIR / "experiments"

MACHINE_TYPES = ["fan", "pump"]


for machine_type in MACHINE_TYPES:

    history_path = (
        EXPERIMENT_DIR
        / f"{machine_type}_training_history.csv"
    )

    # Membaca riwayat training
    with open(
        history_path,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)
        rows = list(reader)

    if not rows:
        raise ValueError(
            f"Training history is empty: {history_path}"
        )

    # Mengambil data epoch dan loss
    epochs = [
        int(row["epoch"]) for row in rows
    ]

    train_losses = [
        float(row["train_loss"]) for row in rows
    ]

    val_losses = [
        float(row["val_loss"]) for row in rows
    ]

    # Mencari validation loss terendah
    best_index = min(
        range(len(val_losses)),
        key=lambda i: val_losses[i]
    )

    print(f"\n=== {machine_type.upper()} TRAINING HISTORY ===")
    print(f"Total epochs : {len(epochs)}")
    print(f"Best epoch   : {epochs[best_index]}")
    print(f"Best val loss: {val_losses[best_index]:.6f}")
    print(f"Last train loss: {train_losses[-1]:.6f}")
    print(f"Last val loss  : {val_losses[-1]:.6f}")

    # Membuat grafik
    plt.figure(figsize=(9, 5))

    plt.plot(
        epochs,
        train_losses,
        label="Training Loss"
    )

    plt.plot(
        epochs,
        val_losses,
        label="Validation Loss"
    )

    plt.xlabel("Epoch")
    plt.ylabel("Mean Squared Error")
    plt.title(
        f"{machine_type.upper()} Autoencoder Training History"
    )

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Menyimpan grafik
    output_path = (
        EXPERIMENT_DIR
        / f"{machine_type}_loss_curve.png"
    )

    plt.savefig(output_path, dpi=150)

    print(f"Graph saved: {output_path}")

    plt.show()
    plt.close()
