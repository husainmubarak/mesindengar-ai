
from pathlib import Path
from collections import defaultdict
import csv
import re

import numpy as np

from sklearn.metrics import roc_auc_score


BASE_DIR = Path(__file__).resolve().parents[1]

EVALUATION_DIR = (
    BASE_DIR
    / "experiments"
    / "evaluation"
)

MACHINE_TYPES = ["fan", "pump"]
DOMAINS = ["source_test", "target_test"]


def analyze_file(machine_type, domain):

    file_path = (
        EVALUATION_DIR
        / f"{machine_type}_{domain}_scores.csv"
    )

    sections = defaultdict(
        lambda: {
            "normal": [],
            "anomaly": []
        }
    )

    with open(
        file_path,
        "r",
        newline="",
        encoding="utf-8"
    ) as file:

        reader = csv.DictReader(file)

        for row in reader:

            filename = row["filename"]

            match = re.search(
                r"section_(\d+)",
                filename
            )

            if match is None:
                print("Invalid section name:", filename)
                continue

            section_id = match.group(1)

            label = row["true_label"]
            score = float(row["anomaly_score"])

            sections[section_id][label].append(score)

    print(
        f"\n{'=' * 55}"
        f"\n{machine_type.upper()} - {domain.upper()}"
        f"\n{'=' * 55}"
    )

    print(
        f"{'Section':<12}"
        f"{'Normal':>10}"
        f"{'Anomaly':>10}"
        f"{'Mean N':>14}"
        f"{'Mean A':>14}"
        f"{'ROC-AUC':>12}"
    )

    for section_id in sorted(sections):

        normal = np.asarray(
            sections[section_id]["normal"]
        )

        anomaly = np.asarray(
            sections[section_id]["anomaly"]
        )

        if len(normal) == 0 or len(anomaly) == 0:

            section_auc = float("nan")

        else:

            labels = np.concatenate([
                np.zeros(len(normal)),
                np.ones(len(anomaly))
            ])

            scores = np.concatenate([
                normal,
                anomaly
            ])

            section_auc = roc_auc_score(
                labels,
                scores
            )

        normal_mean = (
            np.mean(normal)
            if len(normal) else float("nan")
        )

        anomaly_mean = (
            np.mean(anomaly)
            if len(anomaly) else float("nan")
        )

        print(
            f"{section_id:<12}"
            f"{len(normal):>10}"
            f"{len(anomaly):>10}"
            f"{normal_mean:>14.8f}"
            f"{anomaly_mean:>14.8f}"
            f"{section_auc:>12.4f}"
        )


if __name__ == "__main__":

    for machine_type in MACHINE_TYPES:

        for domain in DOMAINS:

            analyze_file(
                machine_type,
                domain
            )

    print("\n=== SECTION ANALYSIS COMPLETE ===")
