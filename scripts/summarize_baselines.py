"""Summarize saved baseline prediction CSVs into JSON and CSV tables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CLASSES = ("real_leather", "vegan_leather")


def summarize(path: Path, model: str, split: str) -> dict:
    with path.open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    result = {"model": model, "split": split, "n": len(rows)}
    recalls = {"b0": [], "cbd": []}
    for method, column in (("b0", "pred_b0"), ("cbd", "pred_ours")):
        correct = sum(r[column] == r["gt"] for r in rows)
        result[f"{method}_accuracy"] = correct / len(rows) * 100
        for class_id in CLASSES:
            class_rows = [r for r in rows if r["gt"] == class_id]
            recall = sum(r[column] == class_id for r in class_rows) / len(class_rows) * 100
            result[f"{method}_{class_id}_recall"] = recall
            recalls[method].append(recall)
        result[f"{method}_balanced_accuracy"] = sum(recalls[method]) / len(CLASSES)
    result["delta_percentage_points"] = result["cbd_accuracy"] - result["b0_accuracy"]
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default="outputs/results")
    args = ap.parse_args()

    out_dir = PROJECT_ROOT / args.out_dir
    models = {
        "laion_clip": "LAION OpenCLIP ViT-B/32",
        "openfashionclip": "OpenFashionCLIP ViT-B/32",
    }
    records = []
    for tag, model in models.items():
        for split in ("train", "val", "test"):
            records.append(summarize(
                out_dir / f"eval_{tag}_{split}.csv", model, split))

    json_path = out_dir / "baseline_summary.json"
    json_path.write_text(
        json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = out_dir / "baseline_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)

    print(json.dumps(records, ensure_ascii=False, indent=2))
    print(f"[summary] {csv_path}")
    print(f"[summary] {json_path}")


if __name__ == "__main__":
    main()
