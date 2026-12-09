
from pathlib import Path
import csv

import numpy as np
import torch

from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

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

EXPERIMENT_DIR = (
    BASE_DIR
    / "experiments"
    / "evaluation"
)

EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)

MACHINE_TYPES = ["fan", "pump"]

TEST_SPLITS = [
    "source_test",
    "target_test"
]

BATCH_SIZE = 32
THRESHOLD_PERCENTILE = 95

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# =====================================
# CREATE DATALOADER
# =====================================

def create_loader(machine_type, split_name):

    manifest_path = (
        MANIFEST_DIR
        / f"{machine_type}_{split_name}.csv"
    )

    if not manifest_path.is_file():
        raise FileNotFoundError(manifest_path)

    dataset = LogMelDataset(
        manifest_path=manifest_path,
        base_dir=BASE_DIR,
        return_metadata=True
    )

    loader = DataLoader(
        dataset=dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available()
    )

    return loader


# =====================================
# LOAD TRAINED MODEL
# =====================================

def load_model(machine_type):

    model_path = (
        MODEL_DIR
        / f"{machine_type}_autoencoder.pth"
    )

    if not model_path.is_file():
        raise FileNotFoundError(model_path)

    checkpoint = torch.load(
        model_path,
        map_location=DEVICE,
        weights_only=True
    )

    model = ConvAutoencoder().to(DEVICE)

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model


# =====================================
# CALCULATE RECONSTRUCTION SCORES
# =====================================

def calculate_scores(model, loader):

    all_scores = []
    all_labels = []
    all_filenames = []

    with torch.no_grad():

        for batch, labels, filenames in loader:

            batch = batch.to(
                DEVICE,
                non_blocking=True
            )

            # Forward pass
            reconstructed = model(batch)

            # MSE untuk setiap file secara individual
            errors = torch.mean(
                (reconstructed - batch) ** 2,
                dim=(1, 2, 3)
            )

            all_scores.extend(
                errors.cpu().numpy().tolist()
            )

            all_labels.extend(
                labels.numpy().tolist()
            )

            all_filenames.extend(filenames)

    return (
        np.asarray(all_scores),
        np.asarray(all_labels),
        all_filenames
    )


# =====================================
# EVALUATION METRICS
# =====================================

def evaluate_metrics(
    machine_type,
    domain,
    labels,
    scores,
    threshold
):

    # Prediksi berdasarkan threshold
    predictions = (
        scores > threshold
    ).astype(int)

    accuracy = accuracy_score(
        labels,
        predictions
    )

    precision = precision_score(
        labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        labels,
        predictions,
        zero_division=0
    )

    roc_auc = roc_auc_score(
        labels,
        scores
    )

    pr_auc = average_precision_score(
        labels,
        scores
    )

    # Urutan: TN, FP, FN, TP
    cm = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = cm.ravel()

    print(f"\n=== {machine_type.upper()} {domain.upper()} ===")

    print(f"Threshold : {threshold:.8f}")
    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1-score  : {f1:.4f}")
    print(f"ROC-AUC   : {roc_auc:.4f}")
    print(f"PR-AUC    : {pr_auc:.4f}")

    print("\nConfusion Matrix:")
    print("                Predicted")
    print("              Normal  Anomaly")
    print(f"Actual Normal   {tn:4d}    {fp:4d}")
    print(f"Actual Anomaly  {fn:4d}    {tp:4d}")

    return {
        "machine_type": machine_type,
        "domain": domain,
        "threshold": threshold,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "true_positive": tp
    }


# =====================================
# SAVE SAMPLE SCORES
# =====================================

def save_scores(
    machine_type,
    domain,
    filenames,
    labels,
    scores,
    predictions,
    threshold
):

    output_path = (
        EXPERIMENT_DIR
        / f"{machine_type}_{domain}_scores.csv"
    )

    with open(
        output_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        writer = csv.writer(file)

        writer.writerow([
            "filename",
            "true_label",
            "anomaly_score",
            "predicted_label",
            "threshold"
        ])

        for filename, label, score, prediction in zip(
            filenames,
            labels,
            scores,
            predictions
        ):

            true_label = (
                "anomaly" if label == 1 else "normal"
            )

            predicted_label = (
                "anomaly" if prediction == 1 else "normal"
            )

            writer.writerow([
                filename,
                true_label,
                float(score),
                predicted_label,
                float(threshold)
            ])

    print(f"Scores saved: {output_path}")


# =====================================
# MAIN EVALUATION
# =====================================

def evaluate_machine(machine_type):

    print("\n" + "=" * 55)
    print(f"EVALUATING {machine_type.upper()} AUTOENCODER")
    print("=" * 55)

    # Memuat model terbaik
    model = load_model(machine_type)

    # ---------------------------------
    # CALIBRATE THRESHOLD
    # ---------------------------------

    print("\nCalculating validation reconstruction scores...")

    val_loader = create_loader(
        machine_type,
        "validation"
    )

    val_scores, val_labels, _ = calculate_scores(
        model,
        val_loader
    )

    # Validasi bahwa seluruh data calibration normal
    if not np.all(val_labels == 0):
        raise ValueError(
            "Threshold calibration requires normal-only data."
        )

    threshold = float(
        np.percentile(
            val_scores,
            THRESHOLD_PERCENTILE
        )
    )

    validation_false_alarms = int(
        np.sum(val_scores > threshold)
    )

    print(f"Validation samples : {len(val_scores)}")
    print(f"Threshold percentile: {THRESHOLD_PERCENTILE}")
    print(f"Anomaly threshold  : {threshold:.8f}")

    print(
        "Validation above threshold:",
        validation_false_alarms
    )

    # ---------------------------------
    # EVALUATE TEST DOMAINS
    # ---------------------------------

    machine_results = []

    for domain in TEST_SPLITS:

        test_loader = create_loader(
            machine_type,
            domain
        )

        scores, labels, filenames = calculate_scores(
            model,
            test_loader
        )

        # Pastikan kedua kelas tersedia
        if set(np.unique(labels)) != {0, 1}:
            raise ValueError(
                f"{domain}: expected normal and anomaly labels."
            )

        predictions = (
            scores > threshold
        ).astype(int)

        metrics = evaluate_metrics(
            machine_type,
            domain,
            labels,
            scores,
            threshold
        )

        save_scores(
            machine_type,
            domain,
            filenames,
            labels,
            scores,
            predictions,
            threshold
        )

        machine_results.append(metrics)

    return machine_results


# =====================================
# MAIN
# =====================================

if __name__ == "__main__":

    print("Device:", DEVICE)

    all_results = []

    for machine_type in MACHINE_TYPES:

        results = evaluate_machine(machine_type)

        all_results.extend(results)

    # ---------------------------------
    # SAVE SUMMARY
    # ---------------------------------

    summary_path = (
        EXPERIMENT_DIR
        / "evaluation_summary.csv"
    )

    with open(
        summary_path,
        "w",
        newline="",
        encoding="utf-8"
    ) as file:

        fieldnames = list(all_results[0].keys())

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(all_results)

    print("\n=== FINAL EVALUATION SUMMARY ===")

    print(
        all_results[0].keys()
    )

    for result in all_results:

        print(
            f"{result['machine_type']:5} "
            f"{result['domain']:12} "
            f"F1: {result['f1_score']:.4f} "
            f"ROC-AUC: {result['roc_auc']:.4f}"
        )

    print(f"\nSummary saved: {summary_path}")
    print("\n=== EVALUATION COMPLETE ===")
