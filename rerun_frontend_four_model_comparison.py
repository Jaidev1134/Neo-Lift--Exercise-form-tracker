"""Run the four-model deadlift comparison with the current frontend as Model 4.

Models 1-3 are reused from the saved legacy-baseline comparison. Model 4 is
freshly analyzed through the same ``analyze_video`` function used by Flask.
The run writes a per-video CSV, a long-form metrics/confusion CSV, a JSON
summary, a readable TXT report, and a PNG chart to a new artifact set so older
results are preserved.
"""

from __future__ import annotations

import csv
import argparse
import json
import math
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from analyze_workout import analyze_video
from calibrate_dataset import stratified_split, unique_samples

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "calibration"
LEGACY_SUMMARY = OUT / "four_model_35_summary.json"
PER_VIDEO_CSV = OUT / "four_model_frontend_35_metrics_per_video.csv"
METRICS_CSV = OUT / "four_model_frontend_35_metrics.csv"
JSON_OUT = OUT / "four_model_frontend_35_metrics.json"
TXT_OUT = OUT / "four_model_frontend_35_metrics.txt"
CHART_OUT = OUT / "four_model_frontend_35_metrics.png"

MODEL_NAMES = {
    "m1": "MediaPipe wrist proxy",
    "m2": "Lucas-Kanade optical flow",
    "m3": "Naive global NCC",
    "m4": "NEO-LIFT frontend (MediaPipe + YOLO)",
}
MODEL_COLORS = ["#6875d9", "#4c9f70", "#e09f3e", "#2274a5"]


def multiclass_metrics(actual: list[Any], predicted: list[Any]) -> dict:
    """Calculate accuracy, per-class/macro/weighted P/R/F1 and a confusion matrix."""
    if not actual:
        return {
            "n": 0,
            "accuracy_pct": None,
            "macro": {"precision": None, "recall": None, "f1": None},
            "weighted": {"precision": None, "recall": None, "f1": None},
            "per_class": {},
            "confusion_matrix": {"labels": [], "matrix": []},
        }

    def label_order(value: Any) -> tuple[int, float | str]:
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return (0, float(value))
        return (1, str(value))

    labels = sorted(set(actual) | set(predicted), key=label_order)
    index = {label: i for i, label in enumerate(labels)}
    matrix = [[0 for _ in labels] for _ in labels]
    for truth, guess in zip(actual, predicted):
        matrix[index[truth]][index[guess]] += 1

    per_class = {}
    total = len(actual)
    weighted_sums = {key: 0.0 for key in ("precision", "recall", "f1")}
    for i, label in enumerate(labels):
        tp = matrix[i][i]
        support = sum(matrix[i])
        predicted_count = sum(matrix[row][i] for row in range(len(labels)))
        precision = tp / predicted_count if predicted_count else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[str(label)] = {
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        for key, value in (("precision", precision), ("recall", recall), ("f1", f1)):
            weighted_sums[key] += value * support

    macro = {
        key: round(statistics.mean(item[key] for item in per_class.values()), 4)
        for key in ("precision", "recall", "f1")
    }
    weighted = {
        key: round(value / total, 4) for key, value in weighted_sums.items()
    }
    accuracy = sum(matrix[i][i] for i in range(len(labels))) / total
    return {
        "n": total,
        "accuracy_pct": round(accuracy * 100, 2),
        "macro": macro,
        "weighted": weighted,
        "per_class": per_class,
        "confusion_matrix": {"labels": labels, "matrix": matrix},
    }


def rep_count_metrics(actual: list[int], predicted: list[int | None]) -> dict:
    """Summarize exact count accuracy, count error and count-as-class metrics."""
    paired = [(truth, guess) for truth, guess in zip(actual, predicted) if guess is not None]
    truths = [truth for truth, _ in paired]
    guesses = [guess for _, guess in paired]
    errors = [abs(truth - guess) for truth, guess in paired]
    scored = multiclass_metrics(truths, guesses)
    scored.update({
        "attempted_videos": len(actual),
        "failed_or_missing": len(actual) - len(paired),
        "exact_count_matches": sum(error == 0 for error in errors),
        "exact_count_accuracy_pct": round(100 * sum(error == 0 for error in errors) / len(actual), 2) if actual else None,
        "mae_reps": round(statistics.mean(errors), 4) if errors else None,
        "rmse_reps": round(math.sqrt(statistics.mean(error * error for error in errors)), 4) if errors else None,
        "median_absolute_error_reps": round(statistics.median(errors), 4) if errors else None,
        "under_count_videos": sum(guess < truth for truth, guess in paired),
        "over_count_videos": sum(guess > truth for truth, guess in paired),
    })
    return scored


def _style_from_result(result: dict) -> str:
    return "sumo" if "SUMO" in str(result.get("exercise_name", "")).upper() else "conventional"


def _view_from_result(result: dict) -> str:
    return "side" if result.get("view_type") == "SIDE_PROFILE" else "front"


def _build_metrics(rows: list[dict]) -> dict:
    expected_reps = [int(row["expected_reps"]) for row in rows]
    models = {}
    for key, name in MODEL_NAMES.items():
        models[name] = {
            "rep_count": rep_count_metrics(expected_reps, [row.get(key) for row in rows]),
        }

    completed = [row for row in rows if row.get("m4_processing_time_sec") is not None]
    times = [float(row["m4_processing_time_sec"]) for row in completed]
    fps_values = [float(row["m4_processing_fps"]) for row in completed if row.get("m4_processing_fps") is not None]
    timing = {
        "model": MODEL_NAMES["m4"],
        "scope": "fresh Model 4 runs only",
        "videos_timed": len(times),
        "mean_seconds": round(statistics.mean(times), 3) if times else None,
        "median_seconds": round(statistics.median(times), 3) if times else None,
        "min_seconds": round(min(times), 3) if times else None,
        "max_seconds": round(max(times), 3) if times else None,
        "mean_processing_fps": round(statistics.mean(fps_values), 3) if fps_values else None,
        "median_processing_fps": round(statistics.median(fps_values), 3) if fps_values else None,
    }

    actual_style = [row["expected_stance"] for row in rows]
    actual_view = [row["expected_view"] for row in rows]
    predicted_style = [row["m4_predicted_stance"] for row in rows]
    predicted_view = [row["m4_predicted_view"] for row in rows]
    classification = {
        "model": MODEL_NAMES["m4"],
        "stance": multiclass_metrics(actual_style, predicted_style),
        "camera_view": multiclass_metrics(actual_view, predicted_view),
        "note": "Stance and view predictions are produced by Model 4 only; the three rep-count baselines do not output these classes.",
    }

    historical_times = {
        MODEL_NAMES[key]: [float(row[f"{key}_historical_runtime_sec"]) for row in rows]
        for key in ("m1", "m2", "m3")
        if rows and rows[0].get(f"{key}_historical_runtime_sec") not in (None, "")
    }
    historical_timing = {
        name: {
            "videos_timed": len(values),
            "mean_seconds": round(statistics.mean(values), 3),
            "median_seconds": round(statistics.median(values), 3),
            "min_seconds": round(min(values), 3),
            "max_seconds": round(max(values), 3),
        }
        for name, values in historical_times.items()
    }

    return {
        "run_started": rows[0]["run_started"] if rows else None,
        "dataset_videos": len(rows),
        "split": {
            "train": sum(row["split"] == "train" for row in rows),
            "assigned_test": sum(row["split"] == "test" for row in rows),
        },
        "test_caveat": "The assigned test clips were examined during development and tuning; this is not an untouched holdout.",
        "model_4_method": (
            "Fresh call to analyze_workout.analyze_video, as used by Flask. This analyzer "
            "combines MediaPipe pose with its YOLO plate-detection path and project rep counter, "
            "subject to the analyzer's tracker selection and fallback logic."
        ),
        "baseline_caveat": (
            "Models 1-3 are reused by video ID from the retained per-video comparison CSV. Their recorded "
            "timings are historical shared-pipeline measurements and are not directly comparable "
            "to fresh Model 4 processing times."
        ),
        "rep_count_metric_definition": (
            "Exact-count accuracy treats only an exact integer match as correct. Precision, recall, "
            "F1 and the confusion matrix treat each distinct rep count as a class. MAE/RMSE measure "
            "absolute/numeric count error."
        ),
        "models": models,
        "model_4_classification": classification,
        "processing_time": timing,
        "historical_baseline_processing_time": historical_timing,
        "per_video": rows,
    }


def _write_metrics_csv(summary: dict) -> None:
    fields = ["section", "model", "dimension", "class_label", "metric", "value", "actual_label", "predicted_label"]
    with METRICS_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()

        def emit(section: str, model: str, dimension: str, metrics: dict) -> None:
            for metric in ("n", "attempted_videos", "failed_or_missing", "exact_count_matches", "exact_count_accuracy_pct", "accuracy_pct", "mae_reps", "rmse_reps", "median_absolute_error_reps", "under_count_videos", "over_count_videos"):
                if metrics.get(metric) is not None:
                    writer.writerow({"section": section, "model": model, "dimension": dimension, "metric": metric, "value": metrics[metric]})
            for average in ("macro", "weighted"):
                for metric, value in metrics.get(average, {}).items():
                    writer.writerow({"section": section, "model": model, "dimension": dimension, "metric": f"{average}_{metric}", "value": value})
            for label, scores in metrics.get("per_class", {}).items():
                for metric, value in scores.items():
                    writer.writerow({"section": section, "model": model, "dimension": dimension, "class_label": label, "metric": metric, "value": value})
            cm = metrics.get("confusion_matrix", {})
            labels = cm.get("labels", [])
            matrix = cm.get("matrix", [])
            for i, actual in enumerate(labels):
                for j, predicted in enumerate(labels):
                    writer.writerow({
                        "section": section,
                        "model": model,
                        "dimension": dimension,
                        "metric": "confusion_matrix_count",
                        "value": matrix[i][j],
                        "actual_label": actual,
                        "predicted_label": predicted,
                    })

        for name, values in summary["models"].items():
            emit("rep_count", name, "rep_count_classification", values["rep_count"])
        for dimension in ("stance", "camera_view"):
            emit("model_4_classification", MODEL_NAMES["m4"], dimension, summary["model_4_classification"][dimension])
        for metric, value in summary["processing_time"].items():
            if isinstance(value, (int, float)):
                writer.writerow({"section": "processing_time", "model": summary["processing_time"]["model"], "dimension": "seconds_or_fps", "metric": metric, "value": value})
        for model, measures in summary["historical_baseline_processing_time"].items():
            for metric, value in measures.items():
                writer.writerow({"section": "historical_processing_time", "model": model, "dimension": "seconds", "metric": metric, "value": value})


def _write_text_report(summary: dict) -> None:
    lines = [
        "NEO-LIFT CV — Four-model comparison",
        f"Run started: {summary['run_started']}",
        f"Videos: {summary['dataset_videos']} (train={summary['split']['train']}, assigned test={summary['split']['assigned_test']})",
        "",
        "Rep-count results (counts treated as classes for P/R/F1 and confusion matrix):",
    ]
    for name, values in summary["models"].items():
        m = values["rep_count"]
        lines.append(
            f"- {name}: exact={m['exact_count_matches']}/{m['attempted_videos']} "
            f"({m['exact_count_accuracy_pct']}%), MAE={m['mae_reps']}, "
            f"macro P/R/F1={m['macro']['precision']}/{m['macro']['recall']}/{m['macro']['f1']}, "
            f"weighted P/R/F1={m['weighted']['precision']}/{m['weighted']['recall']}/{m['weighted']['f1']}"
        )
        cm = m["confusion_matrix"]
        lines.append(f"  Confusion matrix labels={cm['labels']}; rows=actual, columns=predicted: {cm['matrix']}")

    lines.extend(["", f"Model 4 method: {summary['model_4_method']}", "", "Model 4 classification:"])
    for dimension in ("stance", "camera_view"):
        m = summary["model_4_classification"][dimension]
        lines.append(
            f"- {dimension}: accuracy={m['accuracy_pct']}%, "
            f"macro P/R/F1={m['macro']['precision']}/{m['macro']['recall']}/{m['macro']['f1']}, "
            f"weighted P/R/F1={m['weighted']['precision']}/{m['weighted']['recall']}/{m['weighted']['f1']}"
        )
        cm = m["confusion_matrix"]
        lines.append(f"  Confusion matrix labels={cm['labels']}; rows=actual, columns=predicted: {cm['matrix']}")

    timing = summary["processing_time"]
    lines.extend([
        "",
        "Fresh Model 4 processing time:",
        f"- n={timing['videos_timed']}, mean={timing['mean_seconds']}s, median={timing['median_seconds']}s, "
        f"min={timing['min_seconds']}s, max={timing['max_seconds']}s, "
        f"mean FPS={timing['mean_processing_fps']}, median FPS={timing['median_processing_fps']}",
        "",
        "Caveats:",
        f"- {summary['test_caveat']}",
        f"- {summary['baseline_caveat']}",
        "- Rep-count precision/recall/F1 are multiclass scores over rep-count labels, not event-detection metrics.",
        "- Stance/view metrics are available only for Model 4; the baselines do not emit those labels.",
        "",
        "Outputs:",
        f"- Per-video CSV: {PER_VIDEO_CSV}",
        f"- Metrics and confusion-matrix CSV: {METRICS_CSV}",
        f"- JSON: {JSON_OUT}",
        f"- Chart: {CHART_OUT}",
    ])
    TXT_OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_chart(summary: dict) -> None:
    labels = list(MODEL_NAMES.values())
    chart_labels = ["MediaPipe wrist", "Lucas-Kanade", "Global NCC", "NEO-LIFT (MP + YOLO)"]
    values = [summary["models"][label]["rep_count"] for label in labels]
    fig, axes = plt.subplots(2, 2, figsize=(13, 9))

    exact = [item["exact_count_accuracy_pct"] or 0 for item in values]
    bars = axes[0, 0].bar(chart_labels, exact, color=MODEL_COLORS)
    axes[0, 0].set_title("Rep-count exact accuracy")
    axes[0, 0].set_ylabel("Accuracy (%)")
    axes[0, 0].set_ylim(0, 100)
    axes[0, 0].tick_params(axis="x", rotation=12)
    for bar, item in zip(bars, values):
        axes[0, 0].annotate(f"{item['exact_count_matches']}/{item['attempted_videos']}",
                            (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                            xytext=(0, 4), textcoords="offset points", ha="center")

    maes = [item["mae_reps"] or 0 for item in values]
    axes[0, 1].bar(chart_labels, maes, color=MODEL_COLORS)
    axes[0, 1].set_title("Rep-count mean absolute error")
    axes[0, 1].set_ylabel("MAE (reps; lower is better)")
    axes[0, 1].tick_params(axis="x", rotation=12)

    class_metrics = summary["model_4_classification"]
    axes[1, 0].bar(
        ["Stance", "Camera view"],
        [class_metrics["stance"]["accuracy_pct"], class_metrics["camera_view"]["accuracy_pct"]],
        color=["#7a5195", "#ef5675"],
    )
    axes[1, 0].set_title("Model 4 classification accuracy")
    axes[1, 0].set_ylabel("Accuracy (%)")
    axes[1, 0].set_ylim(0, 100)

    timing = summary["processing_time"]
    time_labels = ["Mean", "Median", "Min", "Max"]
    time_values = [timing["mean_seconds"], timing["median_seconds"], timing["min_seconds"], timing["max_seconds"]]
    axes[1, 1].bar(time_labels, time_values, color="#2274a5")
    axes[1, 1].set_title("Model 4 processing time")
    axes[1, 1].set_ylabel("Seconds per video")

    fig.suptitle("Four-model comparison on 35 labeled deadlift clips", fontsize=15)
    fig.tight_layout()
    fig.savefig(CHART_OUT, dpi=170)
    plt.close(fig)


def _load_checkpoint() -> list[dict]:
    with PER_VIDEO_CSV.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 35:
        raise ValueError(f"Expected a complete 35-row checkpoint in {PER_VIDEO_CSV}, found {len(rows)}")
    for row in rows:
        for key in ("id", "expected_reps", "m1", "m2", "m3"):
            row[key] = int(row[key])
        for key in ("m4", "m4_absolute_rep_error", "m4_total_frames"):
            row[key] = int(row[key]) if row.get(key) not in (None, "") else None
        for key in (
            "m4_processing_time_sec", "m4_processing_fps", "m4_wall_time_sec",
            "m1_historical_runtime_sec", "m2_historical_runtime_sec", "m3_historical_runtime_sec",
        ):
            row[key] = float(row[key]) if row.get(key) not in (None, "") else None
        for key in ("m4_stance_correct", "m4_view_correct"):
            row[key] = row.get(key, "").lower() == "true"
        if not row.get("m4_predicted_stance"):
            row["m4_predicted_stance"] = None
        if not row.get("m4_predicted_view"):
            row["m4_predicted_view"] = None
    return rows


def _finalize(rows: list[dict], duplicates: list[str], wall_time: float) -> dict:
    summary = _build_metrics(rows)
    summary["duplicates_excluded"] = duplicates
    summary["benchmark_wall_time_seconds"] = round(wall_time, 2)
    JSON_OUT.write_text(json.dumps(summary, indent=2, allow_nan=False), encoding="utf-8")
    _write_metrics_csv(summary)
    _write_chart(summary)
    _write_text_report(summary)
    print(json.dumps({
        "model_4_rep_count": summary["models"][MODEL_NAMES["m4"]]["rep_count"],
        "model_4_stance_accuracy_pct": summary["model_4_classification"]["stance"]["accuracy_pct"],
        "model_4_view_accuracy_pct": summary["model_4_classification"]["camera_view"]["accuracy_pct"],
        "model_4_processing_time": summary["processing_time"],
        "outputs": [str(PER_VIDEO_CSV), str(METRICS_CSV), str(JSON_OUT), str(TXT_OUT), str(CHART_OUT)],
    }, indent=2))
    return summary


def _load_baseline_predictions() -> dict[int, dict]:
    """Load the preserved M1-M3 predictions, with the original JSON as fallback."""
    if PER_VIDEO_CSV.exists():
        with PER_VIDEO_CSV.open(newline="", encoding="utf-8-sig") as stream:
            saved_rows = list(csv.DictReader(stream))
        by_id = {int(row["id"]): row for row in saved_rows}
        if len(by_id) == 35 and all(all(row.get(key) not in (None, "") for key in ("m1", "m2", "m3")) for row in by_id.values()):
            return by_id

    if LEGACY_SUMMARY.exists():
        with LEGACY_SUMMARY.open(encoding="utf-8-sig") as stream:
            legacy = json.load(stream)
        by_id = {int(row["id"]): row for row in legacy["per_video"]}
        if len(by_id) == 35:
            return by_id

    raise FileNotFoundError(
        "No saved M1-M3 predictions found. Keep the four-model per-video CSV, "
        "or run evaluate_four_models_35.py to recreate the legacy baseline summary."
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--summarize-existing",
        action="store_true",
        help="Build JSON/metrics CSV/TXT/chart from a complete saved per-video CSV without rerunning videos.",
    )
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    samples, duplicates = unique_samples()
    train, test = stratified_split(samples)
    if len(samples) != 35 or len(train) != 30 or len(test) != 5:
        raise ValueError(f"Expected 35 videos and 30/5 split, got {len(samples)} and {len(train)}/{len(test)}")

    if args.summarize_existing:
        rows = _load_checkpoint()
        _finalize(rows, duplicates, sum(float(row.get("m4_wall_time_sec") or 0) for row in rows))
        return

    old_by_id = _load_baseline_predictions()

    test_ids = {sample.video_id for sample in test}
    started_at = time.strftime("%Y-%m-%d %H:%M:%S")
    rows: list[dict] = []
    run_start = time.perf_counter()
    with TXT_OUT.open("w", encoding="utf-8", buffering=1) as log:
        def emit(message: str) -> None:
            print(message, flush=True)
            log.write(message + "\n")

        emit("NEO-LIFT CV four-model comparison")
        emit(f"Started: {started_at}; videos={len(samples)}, train={len(train)}, assigned test={len(test)}")
        emit("Models 1-3 reuse predictions from the retained per-video comparison CSV; Model 4 is freshly run through the Flask analyzer.")
        emit("Model 4: MediaPipe pose + YOLO plate-detection path and project repetition counter, with analyzer fallbacks.")

        for index, sample in enumerate(samples, 1):
            old = old_by_id.get(sample.video_id)
            if old is None:
                raise ValueError(f"Missing baseline results for video ID {sample.video_id}")
            started_video = time.perf_counter()
            result: dict = {}
            try:
                with tempfile.TemporaryDirectory(prefix="neolift_comparison_") as temp_dir:
                    output_path = Path(temp_dir) / "annotated.mp4"
                    result = analyze_video(str(sample.path), str(output_path), web_transcode=True)
                m4 = int(result["total_reps"])
                runtime = float(result["processing_time_sec"])
                fps = float(result["processing_fps"])
                predicted_style = _style_from_result(result)
                predicted_view = _view_from_result(result)
                error = None
            except Exception as exc:
                m4 = None
                runtime = fps = None
                predicted_style = predicted_view = None
                error = f"{type(exc).__name__}: {exc}"

            rows.append({
                "run_started": started_at,
                "video": sample.path.name,
                "id": sample.video_id,
                "split": "test" if sample.video_id in test_ids else "train",
                "expected_reps": sample.reps,
                "expected_stance": sample.style,
                "expected_view": sample.view,
                "m1": int(old["m1"]),
                "m2": int(old["m2"]),
                "m3": int(old["m3"]),
                "m4": m4,
                "m4_absolute_rep_error": abs(m4 - sample.reps) if m4 is not None else None,
                "m4_predicted_stance": predicted_style,
                "m4_stance_correct": predicted_style == sample.style if predicted_style else None,
                "m4_predicted_view": predicted_view,
                "m4_view_correct": predicted_view == sample.view if predicted_view else None,
                "m4_processing_time_sec": round(runtime, 3) if runtime is not None else None,
                "m4_processing_fps": round(fps, 3) if fps is not None else None,
                "m4_total_frames": int(result.get("total_frames", 0)) if m4 is not None else None,
                "m4_wall_time_sec": round(time.perf_counter() - started_video, 3),
                "m1_historical_runtime_sec": old.get("m1_historical_runtime_sec", old.get("time")),
                "m2_historical_runtime_sec": old.get("m2_historical_runtime_sec", old.get("time")),
                "m3_historical_runtime_sec": old.get("m3_historical_runtime_sec", old.get("time")),
                "m4_error": error,
            })
            emit(
                f"[{index:02d}/{len(samples)}] {sample.path.name}: expected={sample.reps}, "
                f"M1={old['m1']}, M2={old['m2']}, M3={old['m3']}, M4={m4 if m4 is not None else 'ERROR'}"
            )
            with PER_VIDEO_CSV.open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    _finalize(rows, duplicates, time.perf_counter() - run_start)


if __name__ == "__main__":
    main()
