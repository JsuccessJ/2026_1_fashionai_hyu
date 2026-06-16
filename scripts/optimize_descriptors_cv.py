"""Select descriptors using repeated stratified CV on train/val only.

The test split is neither loaded nor embedded. Candidate selection maximizes
performance across repeated development folds, penalizing unstable solutions.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.optimize_descriptors import CANDIDATES, sample_subset, subset_score
from src.backbone import get_backbone
from src.embed import descriptor_string, embed_image, embed_texts
from src.utils import load_config, parse_bbox, resolve


def make_folds(y: np.ndarray, repeats: int, folds: int, seed: int) -> list[np.ndarray]:
    result = []
    for repeat in range(repeats):
        rng = random.Random(seed + repeat)
        buckets = [[] for _ in range(folds)]
        for label in (0, 1):
            ids = np.flatnonzero(y == label).tolist()
            rng.shuffle(ids)
            for i, idx in enumerate(ids):
                buckets[i % folds].append(idx)
        result.extend(np.asarray(sorted(bucket), dtype=int) for bucket in buckets)
    return result


def fold_matrices(y: np.ndarray, folds: list[np.ndarray]):
    real_masks = np.zeros((len(folds), len(y)), dtype=np.float32)
    vegan_masks = np.zeros((len(folds), len(y)), dtype=np.float32)
    for row, ids in enumerate(folds):
        real_ids = ids[y[ids] == 0]
        vegan_ids = ids[y[ids] == 1]
        real_masks[row, real_ids] = 1.0 / len(real_ids)
        vegan_masks[row, vegan_ids] = 1.0 / len(vegan_ids)
    return real_masks, vegan_masks


def fold_metrics(
    y: np.ndarray,
    pred: np.ndarray,
    real_masks: np.ndarray,
    vegan_masks: np.ndarray,
):
    real = real_masks @ ((y == 0) & (pred == 0))
    vegan = vegan_masks @ ((y == 1) & (pred == 1))
    return (real + vegan) / 2, real, vegan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=2_000_000)
    ap.add_argument("--seed", type=int, default=20260615)
    ap.add_argument("--fold-seeds", nargs="+", type=int, default=None)
    ap.add_argument("--repeats", type=int, default=8)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--min-size", type=int, default=3)
    ap.add_argument("--max-size", type=int, default=7)
    ap.add_argument("--config", default=None)
    ap.add_argument("--out", default="outputs/descriptor_search_cv.json")
    ap.add_argument("--descriptor-out", default=None)
    ap.add_argument("--source", default="optimized_train_val_cv")
    args = ap.parse_args()

    cfg = load_config(args.config)
    bb = get_backbone(cfg)
    with open(resolve(cfg["paths"]["labels_csv"]), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in {"train", "val"}]
    if any(r["split"] == "test" for r in rows):
        raise AssertionError("test rows must not enter CV search")

    image_embs = []
    for i, row in enumerate(rows, 1):
        image = Image.open(resolve(row["path"]))
        image_embs.append(embed_image(image, parse_bbox(row.get("region_bbox")), bb=bb))
        if i % 20 == 0 or i == len(rows):
            print(f"[cv] embedded development images {i}/{len(rows)}")
    image_emb = torch.cat(image_embs).cpu()
    y = np.asarray([0 if r["class"] == "real_leather" else 1 for r in rows])

    scores = {}
    for class_id, class_name in (
        ("real_leather", "real leather"),
        ("vegan_leather", "vegan (synthetic) leather"),
    ):
        texts = [
            descriptor_string(class_name, candidate.text_en)
            for candidate in CANDIDATES[class_id]
        ]
        text_emb = embed_texts(texts, bb=bb)
        scores[class_id] = (image_emb @ text_emb.T).numpy()

    fold_seeds = args.fold_seeds or [args.seed]
    folds = []
    for fold_seed in fold_seeds:
        folds.extend(make_folds(y, args.repeats, args.folds, fold_seed))
    real_masks, vegan_masks = fold_matrices(y, folds)
    rng = random.Random(args.seed)
    seen = set()
    best = None
    for _ in range(args.trials):
        real_subset = sample_subset(
            rng, len(CANDIDATES["real_leather"]), args.min_size, args.max_size)
        vegan_subset = sample_subset(
            rng, len(CANDIDATES["vegan_leather"]), args.min_size, args.max_size)
        key = (real_subset, vegan_subset)
        if key in seen:
            continue
        seen.add(key)

        margin = (
            subset_score(scores["real_leather"], real_subset)
            - subset_score(scores["vegan_leather"], vegan_subset)
        )
        pred = (margin < 0).astype(int)
        bal, real, vegan = fold_metrics(y, pred, real_masks, vegan_masks)
        full_real = float((pred[y == 0] == 0).mean())
        full_vegan = float((pred[y == 1] == 1).mean())

        # Prefer high lower-tail performance, then mean performance and class
        # balance. This rejects descriptors that only fit one lucky split.
        rank = (
            float(np.quantile(bal, 0.10)),
            float(bal.mean()),
            min(float(real.mean()), float(vegan.mean())),
            min(full_real, full_vegan),
            (full_real + full_vegan) / 2,
            -float(bal.std()),
            -len(real_subset) - len(vegan_subset),
        )
        if best is None or rank > best[0]:
            best = (rank, real_subset, vegan_subset, pred, bal, real, vegan)

    rank, real_subset, vegan_subset, pred, bal, real, vegan = best
    full_real = float((pred[y == 0] == 0).mean())
    full_vegan = float((pred[y == 1] == 1).mean())
    result = {
        "selection_policy": "train_val_repeated_stratified_cv_only",
        "test_used": False,
        "seed": args.seed,
        "unique_trials": len(seen),
        "cv": {
            "fold_seeds": fold_seeds,
            "repeats": args.repeats,
            "folds": args.folds,
            "total_folds": len(folds),
            "balanced_accuracy_mean": float(bal.mean()),
            "balanced_accuracy_std": float(bal.std()),
            "balanced_accuracy_p10": float(np.quantile(bal, 0.10)),
            "real_recall_mean": float(real.mean()),
            "vegan_recall_mean": float(vegan.mean()),
            "development_real_recall": full_real,
            "development_vegan_recall": full_vegan,
        },
        "descriptors": {
            "real_leather": [
                CANDIDATES["real_leather"][i].__dict__ for i in real_subset
            ],
            "vegan_leather": [
                CANDIDATES["vegan_leather"][i].__dict__ for i in vegan_subset
            ],
        },
        "development_errors": [
            rows[i]["path"] for i in range(len(rows)) if pred[i] != y[i]
        ],
    }
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    if args.descriptor_out:
        base_path = resolve(cfg["paths"]["descriptors"])
        base = json.loads(base_path.read_text(encoding="utf-8"))
        final_descriptors = copy.deepcopy(base)
        prefixes = {"real_leather": "rl", "vegan_leather": "vl"}
        for class_id, selected in result["descriptors"].items():
            final_descriptors[class_id]["descriptors"] = [
                {
                    "id": f"{prefixes[class_id]}_{i:03d}",
                    "text_en": descriptor["text_en"],
                    "text_ko": descriptor["text_ko"],
                    "polarity": "positive",
                    "source": args.source,
                    "weight": 1.0,
                }
                for i, descriptor in enumerate(selected, 1)
            ]
        descriptor_out = resolve(args.descriptor_out)
        descriptor_out.parent.mkdir(parents=True, exist_ok=True)
        descriptor_out.write_text(
            json.dumps(final_descriptors, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[cv] descriptor file: {descriptor_out}")

    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[cv] saved: {out}")


if __name__ == "__main__":
    main()
