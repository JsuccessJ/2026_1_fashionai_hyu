"""Build a consolidated summary for the primary model and baselines."""
from __future__ import annotations

import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "outputs" / "results"
CLASSES = ("real_leather", "vegan_leather")

EXPERIMENTS = [
    {
        "model": "Marqo-FashionSigLIP",
        "descriptor_policy": "model-specific train/val CV",
        "tag": None,
    },
    {
        "model": "LAION OpenCLIP ViT-B/32",
        "descriptor_policy": "shared Marqo descriptors",
        "tag": "laion_clip",
    },
    {
        "model": "LAION OpenCLIP ViT-B/32",
        "descriptor_policy": "model-specific train/val CV",
        "tag": "laion_clip_optimized",
    },
    {
        "model": "OpenFashionCLIP ViT-B/32",
        "descriptor_policy": "shared Marqo descriptors",
        "tag": "openfashionclip",
    },
    {
        "model": "OpenFashionCLIP ViT-B/32",
        "descriptor_policy": "model-specific train/val CV",
        "tag": "openfashionclip_optimized",
    },
]


def prediction_path(tag: str | None, split: str) -> Path:
    name = f"eval_{split}.csv" if tag is None else f"eval_{tag}_{split}.csv"
    return RESULTS / name


def summarize(exp: dict, split: str) -> dict:
    with prediction_path(exp["tag"], split).open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out = {
        "model": exp["model"],
        "descriptor_policy": exp["descriptor_policy"],
        "split": split,
        "n": len(rows),
    }
    for method, field in (("b0", "pred_b0"), ("cbd", "pred_ours")):
        out[f"{method}_accuracy"] = (
            sum(r[field] == r["gt"] for r in rows) / len(rows) * 100)
        recalls = []
        for class_id in CLASSES:
            selected = [r for r in rows if r["gt"] == class_id]
            recall = sum(r[field] == class_id for r in selected) / len(selected) * 100
            out[f"{method}_{class_id}_recall"] = recall
            recalls.append(recall)
        out[f"{method}_balanced_accuracy"] = sum(recalls) / len(recalls)
    out["delta_percentage_points"] = out["cbd_accuracy"] - out["b0_accuracy"]
    return out


def main():
    records = [
        summarize(experiment, split)
        for experiment in EXPERIMENTS
        for split in ("train", "val", "test")
    ]
    json_path = RESULTS / "all_model_summary.json"
    csv_path = RESULTS / "all_model_summary.csv"
    json_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    print(json.dumps(records, ensure_ascii=False, indent=2))
    print(f"[summary] {csv_path}")
    print(f"[summary] {json_path}")


if __name__ == "__main__":
    main()
