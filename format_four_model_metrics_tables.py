"""Format saved four-model per-video results as sectioned CSV tables.

Reads the machine-readable per-video comparison and writes a review-friendly
CSV with one table per model, including pass/fail, averages, and Model 4 stance
and camera-view classifications. It does not rerun video analysis.
"""

from __future__ import annotations

import csv
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "calibration"
SOURCE = OUT / "four_model_frontend_35_metrics_per_video.csv"
TARGET = OUT / "four_model_frontend_35_metrics_tables.csv"

MODELS = [
    ("m1", "MediaPipe wrist proxy"),
    ("m2", "Lucas-Kanade optical flow"),
    ("m3", "Naive global NCC"),
    ("m4", "NEO-LIFT frontend (MediaPipe + YOLO)"),
]
HEADERS = [
    "File name",
    "Actual reps",
    "Predicted reps",
    "Processing time (s)",
    "Status",
    "Actual stance",
    "Predicted stance",
    "Actual camera view",
    "Predicted camera view",
]


def average(values: list[float]) -> str:
    return f"{mean(values):.2f}" if values else "N/A"


def main() -> None:
    with SOURCE.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 35:
        raise ValueError(f"Expected 35 saved per-video rows in {SOURCE}, found {len(rows)}")

    with TARGET.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow([
            "NOTE: Model 1-3 per-model processing times were not measured separately; marked N/A. "
            "Model 4 times are fresh analyzer timings."
        ])

        for key, model_name in MODELS:
            writer.writerow([])
            writer.writerow([f"MODEL: {model_name}"])
            writer.writerow(HEADERS)

            actual_reps: list[float] = []
            predicted_reps: list[float] = []
            processing_times: list[float] = []
            correct = 0

            for row in rows:
                actual = int(row["expected_reps"])
                raw_prediction = row.get(key, "")
                predicted = int(raw_prediction) if raw_prediction not in ("", None) else None
                status = "PASS" if predicted == actual else ("FAIL" if predicted is not None else "MISSING")
                correct += status == "PASS"
                actual_reps.append(actual)
                if predicted is not None:
                    predicted_reps.append(predicted)

                raw_time = row.get("m4_processing_time_sec", "") if key == "m4" else ""
                seconds = float(raw_time) if raw_time not in ("", None) else None
                if seconds is not None:
                    processing_times.append(seconds)

                is_model_4 = key == "m4"
                writer.writerow([
                    row["video"],
                    actual,
                    predicted if predicted is not None else "N/A",
                    f"{seconds:.3f}" if seconds is not None else "N/A",
                    status,
                    row.get("expected_stance", "") if is_model_4 else "",
                    row.get("m4_predicted_stance", "") if is_model_4 else "",
                    row.get("expected_view", "") if is_model_4 else "",
                    row.get("m4_predicted_view", "") if is_model_4 else "",
                ])

            accuracy = 100 * correct / len(rows)
            writer.writerow([
                "AVERAGE",
                average(actual_reps),
                average(predicted_reps),
                average(processing_times),
                f"{correct}/{len(rows)} PASS ({accuracy:.2f}%)",
                "",
                "",
                "",
                "",
            ])

            if key == "m4":
                stance_correct = sum(row.get("m4_stance_correct", "").lower() == "true" for row in rows)
                view_correct = sum(row.get("m4_view_correct", "").lower() == "true" for row in rows)
                writer.writerow([
                    "CLASSIFICATION ACCURACY",
                    "",
                    "",
                    "",
                    "",
                    "",
                    f"{stance_correct}/{len(rows)} correct ({100 * stance_correct / len(rows):.2f}%)",
                    "",
                    f"{view_correct}/{len(rows)} correct ({100 * view_correct / len(rows):.2f}%)",
                ])

    print(f"Wrote {TARGET}")


if __name__ == "__main__":
    main()
