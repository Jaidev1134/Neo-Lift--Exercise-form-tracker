"""Reproducible 30/5 calibration benchmark for dataset_deadlift.

Filename labels use v<ID>_<style>_<view>_<reps>.mp4. The parser also accepts
the existing v29 ``front9`` and v30 ``convetional`` spelling variants.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import re
import tempfile
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import mediapipe as mp
import numpy as np

from analyze_workout import analyze_video


ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset_deadlift"
OUT = ROOT / "outputs" / "calibration"
SEED = 20261127
NAME_RE = re.compile(
    r"v(?P<id>\d+)_(?P<style>sumo|conventional|convetional)_"
    r"(?P<view>side|front)_?(?P<reps>\d+)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Sample:
    path: Path
    video_id: int
    style: str
    view: str
    reps: int

    @property
    def group(self) -> str:
        return f"{self.style}_{self.view}"


def parse_sample(path: Path) -> Sample:
    stem = path.stem.lower().replace("convetional", "conventional")
    match = NAME_RE.fullmatch(stem)
    if not match:
        raise ValueError(f"Cannot parse label from filename: {path.name}")
    return Sample(
        path=path,
        video_id=int(match["id"]),
        style=match["style"].lower().replace("convetional", "conventional"),
        view=match["view"].lower(),
        reps=int(match["reps"]),
    )


def unique_samples() -> tuple[list[Sample], list[str]]:
    by_hash: dict[str, Sample] = {}
    duplicates: list[str] = []
    for path in sorted(DATASET.glob("*.mp4")):
        sample = parse_sample(path)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in by_hash:
            duplicates.append(f"{path.name} duplicates {by_hash[digest].path.name}")
            continue
        by_hash[digest] = sample
    samples = sorted(by_hash.values(), key=lambda s: s.video_id)
    ids = [s.video_id for s in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("More than one distinct video has the same v<ID> label")
    return samples, duplicates


def stratified_split(samples: list[Sample]) -> tuple[list[Sample], list[Sample]]:
    """Choose five deterministic holdouts while representing every quadrant."""
    rng = random.Random(SEED)
    groups: dict[str, list[Sample]] = defaultdict(list)
    for sample in samples:
        groups[sample.group].append(sample)
    if len(samples) < 5 or len(groups) < 4:
        raise ValueError("Need at least five samples spanning all four style/view groups")

    # Reserve one test item from each quadrant, then allocate the fifth slot
    # proportionally to the remaining group sizes using largest remainders.
    test: list[Sample] = []
    remaining: dict[str, list[Sample]] = {}
    for group in sorted(groups):
        members = sorted(groups[group], key=lambda s: s.video_id)
        rng.shuffle(members)
        test.append(members.pop())
        remaining[group] = members
    slots = 5 - len(test)
    total_remaining = sum(map(len, remaining.values()))
    quotas = {g: slots * len(v) / total_remaining for g, v in remaining.items()}
    allocations = {g: int(q) for g, q in quotas.items()}
    left = slots - sum(allocations.values())
    for group in sorted(quotas, key=lambda g: (quotas[g] - allocations[g], g), reverse=True)[:left]:
        allocations[group] += 1
    for group, count in allocations.items():
        test.extend(remaining[group][:count])

    test_ids = {s.video_id for s in test}
    train = [s for s in samples if s.video_id not in test_ids]
    return train, sorted(test, key=lambda s: s.video_id)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-baseline", action="store_true", help="Only write the parsed split manifest")
    args = parser.parse_args()

    samples, duplicates = unique_samples()
    if len(samples) != 35:
        raise ValueError(f"Expected 35 unique videos, found {len(samples)}")
    train, test = stratified_split(samples)
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "seed": SEED,
        "train_ids": [s.video_id for s in train],
        "test_ids": [s.video_id for s in test],
        "duplicates_excluded": duplicates,
        "groups": {
            group: {
                "train_ids": [s.video_id for s in train if s.group == group],
                "test_ids": [s.video_id for s in test if s.group == group],
            }
            for group in sorted({s.group for s in samples})
        },
    }
    (OUT / "split_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Parsed {len(samples)} unique videos; train={len(train)}, test={len(test)}; seed={SEED}")
    for group, parts in manifest["groups"].items():
        print(f"{group}: train {len(parts['train_ids'])}, test {len(parts['test_ids'])}")
    for duplicate in duplicates:
        print(f"Excluded duplicate: {duplicate}")
    if args.skip_baseline:
        return

    rows = []
    all_errors: list[int] = []
    test_errors: list[int] = []
    test_ids = {s.video_id for s in test}
    for index, sample in enumerate(samples, 1):
        print(f"[{index}/{len(samples)}] Baseline {sample.path.name}", flush=True)
        # Keep generated baseline videos outside the repository and remove them
        # as soon as the count has been captured.
        with tempfile.TemporaryDirectory(prefix="neolift_baseline_") as temp_dir:
            output = Path(temp_dir) / "annotated.mp4"
            result = analyze_video(str(sample.path), str(output))
        predicted = int(result["total_reps"])
        error = abs(predicted - sample.reps)
        predicted_style = "sumo" if "SUMO" in result.get("exercise_name", "").upper() else "conventional"
        predicted_view = "side" if result.get("view_type") == "SIDE_PROFILE" else "front"
        all_errors.append(error)
        if sample.video_id in test_ids:
            test_errors.append(error)
        rows.append({
            "video": sample.path.name,
            "id": sample.video_id,
            "style": sample.style,
            "view": sample.view,
            "split": "test" if sample.video_id in test_ids else "train",
            "expected_reps": sample.reps,
            "predicted_reps": predicted,
            "absolute_error": error,
            "processing_time_sec": result.get("processing_time_sec"),
            "processing_fps": result.get("processing_fps"),
            "error_type": "under" if predicted < sample.reps else ("over" if predicted > sample.reps else "exact"),
            "predicted_style": predicted_style,
            "predicted_view": predicted_view,
            "style_correct": predicted_style == sample.style,
            "view_correct": predicted_view == sample.view,
            "exact": predicted == sample.reps,
            **{
                f"feature_{name}": value
                for name, value in result.get("geometry_features", {}).items()
            },
        })
    with (OUT / "baseline.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    report = {
        "runtime": {
            "mediapipe": mp.__version__,
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "unique_videos": len(samples),
        "processing_time_sec": {
            "mean": float(np.mean([row["processing_time_sec"] for row in rows])),
            "median": float(np.median([row["processing_time_sec"] for row in rows])),
            "min": float(np.min([row["processing_time_sec"] for row in rows])),
            "max": float(np.max([row["processing_time_sec"] for row in rows])),
        },
        "processing_fps": {
            "mean": float(np.mean([row["processing_fps"] for row in rows])),
            "median": float(np.median([row["processing_fps"] for row in rows])),
        },
        "split": {"train": len(train), "test": len(test)},
        "overall": {
            "exact_accuracy": sum(row["exact"] for row in rows) / len(rows),
            "mae": sum(all_errors) / len(all_errors),
            "under_count": sum(row["error_type"] == "under" for row in rows),
            "over_count": sum(row["error_type"] == "over" for row in rows),
            "style_accuracy": sum(row["style_correct"] for row in rows) / len(rows),
            "view_accuracy": sum(row["view_correct"] for row in rows) / len(rows),
        },
        "test": {
            "exact_accuracy": sum(row["exact"] for row in rows if row["split"] == "test") / len(test),
            "mae": sum(test_errors) / len(test_errors),
            "under_count": sum(row["error_type"] == "under" for row in rows if row["split"] == "test"),
            "over_count": sum(row["error_type"] == "over" for row in rows if row["split"] == "test"),
            "style_accuracy": sum(row["style_correct"] for row in rows if row["split"] == "test") / len(test),
            "view_accuracy": sum(row["view_correct"] for row in rows if row["split"] == "test") / len(test),
        },
        "train": {
            "exact_accuracy": sum(row["exact"] for row in rows if row["split"] == "train") / len(train),
            "mae": sum(row["absolute_error"] for row in rows if row["split"] == "train") / len(train),
            "style_accuracy": sum(row["style_correct"] for row in rows if row["split"] == "train") / len(train),
            "view_accuracy": sum(row["view_correct"] for row in rows if row["split"] == "train") / len(train),
        },
        "per_group": {},
    }
    for group in sorted({s.group for s in samples}):
        subset = [r for r in rows if f"{r['style']}_{r['view']}" == group]
        report["per_group"][group] = {
            "n": len(subset),
            "exact_accuracy": sum(r["exact"] for r in subset) / len(subset),
            "mae": sum(r["absolute_error"] for r in subset) / len(subset),
        }
    (OUT / "baseline_summary.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
