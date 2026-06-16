"""Search descriptor subsets on train/val while keeping test untouched.

The script embeds every image and candidate descriptor once, then searches
descriptor subsets with deterministic random sampling. Selection is based on
train performance first; validation metrics choose among the strongest train
configurations. The test split is never read here.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.backbone import get_backbone
from src.embed import descriptor_string, embed_image, embed_texts
from src.utils import load_config, parse_bbox, resolve


@dataclass(frozen=True)
class Candidate:
    text_en: str
    text_ko: str


CANDIDATES = {
    "real_leather": [
        Candidate("an irregular non-repeating natural grain pattern", "반복되지 않는 불규칙한 천연 결 무늬"),
        Candidate("natural wrinkles and organic creases of uneven depth", "깊이가 고르지 않은 자연스러운 주름과 접힘"),
        Candidate("fine visible pores scattered irregularly across the surface", "표면에 불규칙하게 흩어진 미세 모공"),
        Candidate("subtle uneven color variation across the hide", "가죽 표면 전반의 미묘하고 불균일한 색 변화"),
        Candidate("grain size and spacing vary naturally across the surface", "표면 위치에 따라 자연스럽게 달라지는 결의 크기와 간격"),
        Candidate("soft uneven luster rather than a plastic-coated shine", "플라스틱 코팅 광택과 다른 부드럽고 불균일한 윤기"),
        Candidate("organic branching crease lines in the leather surface", "가죽 표면의 유기적으로 갈라지는 주름선"),
        Candidate("a naturally pebbled surface with irregularly shaped cells", "불규칙한 셀 형태의 자연스러운 오돌토돌한 표면"),
        Candidate("small imperfections and nonuniform marks in the grain", "결에 나타나는 작은 흠과 불균일한 흔적"),
        Candidate("a supple wrinkled hide surface with rounded folds", "둥근 접힘이 있는 유연하고 주름진 원피 표면"),
        Candidate("natural leather grain with pores and fine crease networks", "모공과 미세 주름망이 보이는 천연 가죽 결"),
        Candidate("matte to softly reflective natural leather texture", "무광에서 은은한 반사광을 보이는 천연 가죽 질감"),
        Candidate("dense fine grain that remains slightly irregular", "조밀하지만 미세하게 불규칙한 결"),
        Candidate("random variations in surface roughness and grain direction", "표면 거칠기와 결 방향의 무작위 변화"),
        Candidate("close-up photo of genuine natural leather hide", "천연 가죽 원피를 확대한 모습"),
        Candidate("worn natural creases and a subtle leather patina", "마모로 생긴 자연스러운 주름과 은은한 가죽 파티나"),
        Candidate("irregular elongated wrinkles following natural folds", "자연스러운 접힘을 따라 생긴 불규칙하고 긴 주름"),
        Candidate("nonuniform pores embedded within an organic grain", "유기적인 결 속에 불균일하게 분포한 모공"),
        Candidate("a fibrous-looking natural surface without a sealed coating", "밀폐된 코팅 없이 섬유감이 보이는 천연 표면"),
    ],
    "vegan_leather": [
        Candidate("a repetitive machine-embossed grain pattern", "기계로 찍어낸 반복적인 엠보싱 결 무늬"),
        Candidate("a smooth sealed surface with no visible natural pores", "자연 모공이 보이지 않는 매끈하게 코팅된 표면"),
        Candidate("an artificial plastic-like glossy coating", "플라스틱처럼 보이는 인공적인 광택 코팅"),
        Candidate("highly uniform texture repeated across the surface", "표면 전체에 반복되는 매우 균일한 질감"),
        Candidate("perfectly even color with little natural variation", "자연스러운 변화가 거의 없는 완전히 균일한 색상"),
        Candidate("regularly spaced bumps pressed into a synthetic surface", "합성 표면에 일정한 간격으로 찍힌 돌기"),
        Candidate("bright specular highlights on a polyurethane-like coating", "폴리우레탄 코팅처럼 강하고 선명한 반사광"),
        Candidate("a flat poreless sheet with a synthetic finish", "합성 마감의 평평하고 모공 없는 시트 표면"),
        Candidate("uniform shallow grain with identical repeated shapes", "동일한 모양이 반복되는 얕고 균일한 결"),
        Candidate("a slick glossy surface that looks manufactured", "공산품처럼 보이는 미끄럽고 반짝이는 표면"),
        Candidate("sharp geometric embossing arranged in a regular grid", "규칙적인 격자로 배열된 선명한 기하학 엠보싱"),
        Candidate("synthetic leather with a smooth plastic-coated face", "매끈한 플라스틱 코팅 면을 가진 합성 가죽"),
        Candidate("consistent grain size and spacing across the material", "소재 전체에서 일정한 결 크기와 간격"),
        Candidate("a shiny vinyl-like surface with broad reflections", "넓은 반사광이 나타나는 비닐 같은 광택 표면"),
        Candidate("a machine-made leather imitation with regular texture", "규칙적인 질감의 기계 제작 가죽 모조품"),
        Candidate("an even pebble pattern without organic variation", "유기적 변화 없이 고른 오돌토돌 패턴"),
        Candidate("a clean coated surface with crisp artificial highlights", "선명한 인공 반사광이 보이는 깨끗한 코팅 표면"),
        Candidate("smooth synthetic folds with a glossy finish", "광택 마감과 매끄러운 접힘을 가진 합성 소재"),
        Candidate("a thin uniform synthetic sheet with sealed edges", "가장자리가 코팅된 얇고 균일한 합성 시트"),
    ],
}


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> tuple[float, float, float]:
    recalls = []
    for label in (0, 1):
        mask = y_true == label
        recalls.append(float((y_pred[mask] == label).mean()))
    return (sum(recalls) / 2, recalls[0], recalls[1])


def subset_score(scores: np.ndarray, subset: tuple[int, ...]) -> np.ndarray:
    return scores[:, subset].mean(axis=1)


def sample_subset(rng: random.Random, n: int, min_size: int, max_size: int) -> tuple[int, ...]:
    size = rng.randint(min_size, min(max_size, n))
    return tuple(sorted(rng.sample(range(n), size)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=120000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--top-train", type=int, default=1000)
    ap.add_argument("--min-size", type=int, default=3)
    ap.add_argument("--max-size", type=int, default=6)
    ap.add_argument("--out", default="outputs/descriptor_search.json")
    args = ap.parse_args()

    cfg = load_config()
    bb = get_backbone(cfg)

    with open(resolve(cfg["paths"]["labels_csv"]), encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] in {"train", "val"}]

    image_embs = []
    labels = []
    splits = []
    paths = []
    for i, row in enumerate(rows, 1):
        img = Image.open(resolve(row["path"]))
        image_embs.append(embed_image(img, parse_bbox(row.get("region_bbox")), bb=bb))
        labels.append(0 if row["class"] == "real_leather" else 1)
        splits.append(row["split"])
        paths.append(row["path"])
        if i % 20 == 0 or i == len(rows):
            print(f"[optimize] embedded images {i}/{len(rows)}")
    image_emb = torch.cat(image_embs).cpu()

    candidate_scores = {}
    for class_id, candidates in CANDIDATES.items():
        class_name = "real leather" if class_id == "real_leather" else "vegan (synthetic) leather"
        texts = [descriptor_string(class_name, c.text_en) for c in candidates]
        text_emb = embed_texts(texts, bb=bb)
        candidate_scores[class_id] = (image_emb @ text_emb.T).numpy()

    y = np.asarray(labels)
    train_mask = np.asarray([s == "train" for s in splits])
    val_mask = np.asarray([s == "val" for s in splits])
    real_scores = candidate_scores["real_leather"]
    vegan_scores = candidate_scores["vegan_leather"]

    rng = random.Random(args.seed)
    seen = set()
    train_ranked = []
    for trial in range(args.trials):
        real_subset = sample_subset(
            rng, len(CANDIDATES["real_leather"]), args.min_size, args.max_size)
        vegan_subset = sample_subset(
            rng, len(CANDIDATES["vegan_leather"]), args.min_size, args.max_size)
        key = (real_subset, vegan_subset)
        if key in seen:
            continue
        seen.add(key)

        margin = subset_score(real_scores, real_subset) - subset_score(vegan_scores, vegan_subset)
        pred = (margin < 0).astype(int)
        train_bal, train_real, train_vegan = balanced_accuracy(y[train_mask], pred[train_mask])
        train_margin = float(np.mean(np.abs(margin[train_mask])))
        rank = (
            train_real,
            train_bal,
            train_vegan,
            train_margin,
            -len(real_subset) - len(vegan_subset),
        )
        train_ranked.append((rank, real_subset, vegan_subset, margin, pred))

    train_ranked.sort(key=lambda x: x[0], reverse=True)
    finalists = train_ranked[: args.top_train]

    evaluated = []
    for train_rank, real_subset, vegan_subset, margin, pred in finalists:
        val_bal, val_real, val_vegan = balanced_accuracy(y[val_mask], pred[val_mask])
        val_margin = float(np.mean(np.abs(margin[val_mask])))
        # Protect real-leather recall on both development partitions before
        # optimizing balance. This avoids a high aggregate score that is
        # achieved by over-predicting vegan leather.
        final_rank = (
            min(train_rank[0], val_real),
            (train_rank[0] + val_real) / 2,
            min(train_rank[2], val_vegan),
            val_bal,
            train_rank[1],
            val_margin,
            train_rank[4],
        )
        evaluated.append((final_rank, train_rank, real_subset, vegan_subset, margin, pred))
    evaluated.sort(key=lambda x: x[0], reverse=True)
    best = evaluated[0]
    final_rank, train_rank, real_subset, vegan_subset, margin, pred = best

    train_metrics = balanced_accuracy(y[train_mask], pred[train_mask])
    val_metrics = balanced_accuracy(y[val_mask], pred[val_mask])
    mistakes = [
        {"path": p, "split": s, "label": int(label), "prediction": int(pr), "margin": round(float(m), 6)}
        for p, s, label, pr, m in zip(paths, splits, y, pred, margin)
        if label != pr
    ]

    result = {
        "seed": args.seed,
        "trials": len(seen),
        "selection": {
            "train_balanced_accuracy": train_metrics[0],
            "train_real_recall": train_metrics[1],
            "train_vegan_recall": train_metrics[2],
            "val_balanced_accuracy": val_metrics[0],
            "val_real_recall": val_metrics[1],
            "val_vegan_recall": val_metrics[2],
        },
        "descriptors": {
            "real_leather": [
                {"text_en": CANDIDATES["real_leather"][i].text_en,
                 "text_ko": CANDIDATES["real_leather"][i].text_ko}
                for i in real_subset
            ],
            "vegan_leather": [
                {"text_en": CANDIDATES["vegan_leather"][i].text_en,
                 "text_ko": CANDIDATES["vegan_leather"][i].text_ko}
                for i in vegan_subset
            ],
        },
        "mistakes": mistakes,
    }
    out = resolve(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(result["selection"], indent=2))
    print("[real_leather]")
    for d in result["descriptors"]["real_leather"]:
        print(" -", d["text_en"])
    print("[vegan_leather]")
    for d in result["descriptors"]["vegan_leather"]:
        print(" -", d["text_en"])
    print(f"[optimize] saved: {out}")


if __name__ == "__main__":
    main()
