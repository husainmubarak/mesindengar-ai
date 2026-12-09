
from pathlib import Path
import csv

import numpy as np
import matplotlib.pyplot as plt


BASE_DIR = Path(__file__).resolve().parents[1]

EVALUATION_DIR = (
    BASE_DIR
    / "experiments"
    / "evaluation"
)

MACHINE_TYPES = ["fan", "pump"]
DOMAINS = ["source_test", "target_test"]


def load_scores(machine_type, domain):

    file_path = (
        EVALUATION_DIR
        / f"{machine_type}_{domain}_scores.csv"
    )

    with open(
        file_path,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)
        rows = list(reader)

    normal_scores = np.array([
        float(row["anomaly_score"])
        for row in rows
        if row["true_label"] == "normal"
    ])

    anomaly_scores = np.array([
        float(row["anomaly_score"])
        for row in rows
        if row["true_label"] == "anomaly"
    ])

    threshold = float(rows[0]["threshold"])

    return normal_scores, anomaly_scores, threshold


def print_statistics(
    machine_type,
    domain,
    normal_scores,
    anomaly_scores,
    threshold
):

    print(
        f"\n=== {machine_type.upper()} "
        f"{domain.upper()} ==="
    )

    for label, scores in [
        ("Normal", normal_scores),
        ("Anomaly", anomaly_scores)
    ]:

        print(f"\n{label} scores:")
        print(f"Count  : {len(scores)}")
        print(f"Mean   : {np.mean(scores):.8f}")
        print(f"Median : {np.median(scores):.8f}")
        print(f"Std    : {np.std(scores):.8f}")
        print(f"P90    : {np.percentile(scores, 90):.8f}")
        print(f"P95    : {np.percentile(scores, 95):.8f}")
        print(f"P99    : {np.percentile(scores, 99):.8f}")

        above_threshold = np.mean(
            scores > threshold
        ) * 100

        print(
            f"Above threshold: {above_threshold:.2f}%"
        )

    print(f"\nThreshold: {threshold:.8f}")


def plot_distributions():

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(13, 9)
    )

    axes = axes.flatten()

    plot_index = 0

    for machine_type in MACHINE_TYPES:

        for domain in DOMAINS:

            normal_scores, anomaly_scores, threshold = (
                load_scores(machine_type, domain)
            )

            print_statistics(
                machine_type,
                domain,
                normal_scores,
                anomaly_scores,
                threshold
            )

            ax = axes[plot_index]

            # Histogram normal
            ax.hist(
                normal_scores,
                bins=40,
                alpha=0.6,
                density=True,
                label="Normal"
            )

            # Histogram anomaly
            ax.hist(
                anomaly_scores,
                bins=40,
                alpha=0.6,
                density=True,
                label="Anomaly"
            )

            # Threshold
            ax.axvline(
                threshold,
                linestyle="--",
                linewidth=2,
                label="Threshold"
            )

            ax.set_title(
                f"{machine_type.upper()} - {domain.upper()}"
            )

            ax.set_xlabel("Reconstruction Error")
            ax.set_ylabel("Density")
            ax.legend()
            ax.grid(True, alpha=0.3)

            plot_index += 1

    plt.tight_layout()

    output_path = (
        EVALUATION_DIR
        / "score_distributions.png"
    )

    plt.savefig(
        output_path,
        dpi=150
    )

    print(f"\nGraph saved: {output_path}")

    plt.show()
    plt.close()


if __name__ == "__main__":

    plot_distributions()

    print("\n=== SCORE ANALYSIS COMPLETE ===")
