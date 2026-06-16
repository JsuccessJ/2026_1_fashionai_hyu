"""평가 스크립트 (명세서 §12, Phase 2).

베이스라인:
- B0  : 클래스명만 비교 ("real leather" vs "vegan (synthetic) leather") — CBD 효과 측정 기준
- Ours: CBD 묘사문 평균 (s(c,x))

출력: split 별 top-1 accuracy, ∆(Ours − B0), 이미지별 예측 CSV

사용:
  python -m src.eval --split test
  python -m src.eval --split all
"""
import argparse
import csv
import json
import re

import torch
from PIL import Image

from .backbone import get_backbone
from .embed import build_or_load_bank, embed_image, embed_texts
from .score import predict, score_image
from .utils import load_config, load_json, parse_bbox, resolve


def load_rows(labels_csv, split):
    rows = []
    with open(resolve(labels_csv), encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if split == "all" or r["split"] == split:
                rows.append(r)
    return rows


def b0_classifier(descriptors_json, bb):
    """B0: 클래스명 임베딩만으로 분류 (CBD 미적용 제로샷)."""
    class_ids = list(descriptors_json.keys())
    names = [descriptors_json[c]["name_en"] for c in class_ids]
    name_emb = embed_texts(names, bb=bb)  # [C, dim]

    def classify(img_emb: torch.Tensor) -> str:
        sims = (img_emb @ name_emb.T).squeeze(0)
        return class_ids[int(sims.argmax())]

    return classify


def main():
    ap = argparse.ArgumentParser(description="B0 vs Ours 평가 (§12)")
    ap.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    ap.add_argument("--config", default=None)
    ap.add_argument("--tag", default=None, help="결과 파일명 태그")
    args = ap.parse_args()

    cfg = load_config(args.config)
    bb = get_backbone(cfg)
    descriptors = load_json(cfg["paths"]["descriptors"])
    bank_emb, index = build_or_load_bank(descriptors, cfg["paths"]["text_embeddings_cache"], bb)
    b0 = b0_classifier(descriptors, bb)

    rows = load_rows(cfg["paths"]["labels_csv"], args.split)
    if not rows:
        raise SystemExit(f"split={args.split} 에 해당하는 데이터가 없습니다. labels.csv 확인.")

    n = len(rows)
    correct_b0 = correct_ours = 0
    records = []
    for i, r in enumerate(rows, 1):
        img = Image.open(resolve(r["path"]))
        bbox = parse_bbox(r.get("region_bbox"))
        img_emb = embed_image(img, bbox=bbox, bb=bb)

        pred_b0 = b0(img_emb)
        _, per_class = score_image(img_emb, bank_emb, index)
        pred_ours, _ = predict(per_class)

        gt = r["class"]
        correct_b0 += int(pred_b0 == gt)
        correct_ours += int(pred_ours == gt)
        records.append({"path": r["path"], "gt": gt, "pred_b0": pred_b0, "pred_ours": pred_ours})
        if i % 20 == 0 or i == n:
            print(f"[eval] {i}/{n} ...")

    acc_b0 = correct_b0 / n * 100
    acc_ours = correct_ours / n * 100

    print("\n========== 평가 결과 (§12, model=%s, split=%s, n=%d) =========="
          % (bb.name, args.split, n))
    print(f"  B0  (클래스명만)      : {acc_b0:6.2f} %")
    print(f"  Ours(CBD 묘사문 평균) : {acc_ours:6.2f} %")
    print(f"  ∆ (Ours − B0)        : {acc_ours - acc_b0:+6.2f} %p")
    print("=====================================================")

    tag = args.tag or re.sub(r"[^a-z0-9]+", "_", bb.name.lower()).strip("_")
    out = resolve(f"outputs/results/eval_{tag}_{args.split}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "gt", "pred_b0", "pred_ours"])
        w.writeheader()
        w.writerows(records)
    print(f"[eval] per-image 결과 저장 → {out}")

    metrics = {
        "model": bb.name,
        "split": args.split,
        "n": n,
        "b0_accuracy": round(acc_b0, 4),
        "cbd_accuracy": round(acc_ours, 4),
        "delta_percentage_points": round(acc_ours - acc_b0, 4),
    }
    metrics_out = resolve(f"outputs/results/metrics_{tag}_{args.split}.json")
    metrics_out.write_text(
        json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[eval] metrics 저장 → {metrics_out}")


if __name__ == "__main__":
    main()
