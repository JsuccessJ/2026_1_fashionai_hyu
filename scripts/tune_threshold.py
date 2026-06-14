"""동물부속 임계값(animal_part_threshold) 튜닝 (명세서 §8.5, §12.3-4).

[이 스크립트가 푸는 문제]
동물성 미세부속 탐지는 "각 부속 묘사문과의 일치도(match_pct)가 임계값 이상이면 플래그"한다.
임계값이 너무 낮으면 → 멀쩡한 옷도 다 플래그(거짓 양성), 너무 높으면 → 진짜 부속도 놓침(거짓 음성).
정답이 붙은 val 데이터로 "양성/음성을 가장 잘 가르는" 임계값을 찾아 고정한다(test 에는 그대로 적용).

[필요한 데이터 형식]  val 이미지 CSV (기본: data/labels.csv) 에 아래 컬럼이 있어야 한다:
  - path         : 이미지 경로
  - animal_part  : 1 = 동물성 부속이 보임(양성) / 0 = 없음(음성)   ← 사람이 라벨링
  - (split)      : 있으면 --split 로 거름 (기본 val)

[동작]
  각 이미지에 대해, 모든 동물부속 묘사문 중 '최댓값 match_pct' 를 그 이미지의 점수로 본다.
  임계값을 0~100 으로 쓸면서 (예측 flag = 점수 ≥ 임계값) 을 라벨과 비교 → precision/recall/F1/accuracy.
  F1 이 가장 큰 임계값을 추천(동률이면 더 높은 임계값 = 거짓 양성 적은 쪽).

[사용]
  python scripts/tune_threshold.py --split val
  python scripts/tune_threshold.py --csv data/animal_val.csv --split all
"""
import argparse
import csv
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import torch
from PIL import Image

from src.infer import FashionCBD
from src.score import to_match_pct
from src.embed import embed_image
from src.utils import resolve, parse_bbox


def image_part_score(p: FashionCBD, img, bbox=None) -> float:
    """이미지의 '동물부속 최대 일치도(%)' = 모든 부속 묘사문 match_pct 의 최댓값."""
    emb = embed_image(img, bbox=bbox, bb=p.bb)
    phi = (emb @ p.parts_emb.T).squeeze(0)
    pct = to_match_pct(phi, p.bb.logit_scale, p.bb.logit_bias)
    return float(pct.max())


def prf(tp, fp, fn):
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


def main():
    ap = argparse.ArgumentParser(description="동물부속 임계값 튜닝 (§8.5)")
    ap.add_argument("--csv", default="data/labels.csv")
    ap.add_argument("--split", default="val", help="val/test/all (해당 split 만 사용)")
    ap.add_argument("--config", default=None)
    args = ap.parse_args()

    csv_path = resolve(args.csv)
    rows = []
    with open(csv_path, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "animal_part" not in (reader.fieldnames or []):
            raise SystemExit(
                f"[튜닝 불가] {csv_path} 에 'animal_part' 컬럼이 없습니다.\n"
                "  → 각 이미지에 동물성 부속이 보이면 1, 없으면 0 으로 라벨링한 컬럼을 추가하세요.\n"
                "    (양성 수십 장 + 음성 수십 장이면 충분히 시작 가능. 명세서 §12.3-4)")
        for r in reader:
            if args.split == "all" or r.get("split") == args.split:
                rows.append(r)

    if not rows:
        raise SystemExit(f"split={args.split} 데이터가 없습니다.")
    n_pos = sum(int(r["animal_part"]) for r in rows)
    n_neg = len(rows) - n_pos
    print(f"[tune] {len(rows)}장 (양성 {n_pos} / 음성 {n_neg}) 로 임계값 탐색")
    if n_pos == 0 or n_neg == 0:
        print("⚠️  양성/음성 한쪽이 0 입니다. 임계값 튜닝은 양쪽이 모두 있어야 의미가 있습니다.")

    p = FashionCBD(args.config)
    scored = []
    for i, r in enumerate(rows, 1):
        img = Image.open(resolve(r["path"]))
        s = image_part_score(p, img, bbox=parse_bbox(r.get("region_bbox")))
        scored.append((s, int(r["animal_part"])))
        if i % 20 == 0 or i == len(rows):
            print(f"[tune] scored {i}/{len(rows)}")

    # 임계값 0,5,...,100 을 쓸며 지표 계산
    print(f"\n{'thr%':>5} {'TP':>4} {'FP':>4} {'FN':>4} {'prec':>6} {'recall':>7} {'F1':>6} {'acc':>6}")
    best = None
    for thr in [t / 2 for t in range(0, 201)]:  # 0.0 ~ 100.0, 0.5 단위
        tp = sum(1 for s, y in scored if s >= thr and y == 1)
        fp = sum(1 for s, y in scored if s >= thr and y == 0)
        fn = sum(1 for s, y in scored if s < thr and y == 1)
        tn = len(scored) - tp - fp - fn
        precision, recall, f1 = prf(tp, fp, fn)
        acc = (tp + tn) / len(scored)
        # F1 최대(동률이면 더 높은 thr = 거짓양성 적은 쪽)
        if best is None or (f1, thr) > (best["f1"], best["thr"]):
            best = {"thr": thr, "tp": tp, "fp": fp, "fn": fn, "prec": precision,
                    "recall": recall, "f1": f1, "acc": acc}
        if abs(thr - round(thr / 5) * 5) < 1e-9:  # 5 단위만 출력
            print(f"{thr:5.0f} {tp:4d} {fp:4d} {fn:4d} {precision:6.2f} {recall:7.2f} {f1:6.3f} {acc:6.2f}")

    print("\n========== 추천 임계값 (F1 최대) ==========")
    print(f"  animal_part_threshold = {best['thr']:.1f}")
    print(f"  (precision={best['prec']:.2f}, recall={best['recall']:.2f}, "
          f"F1={best['f1']:.3f}, accuracy={best['acc']:.2f})")
    print("===========================================")
    print("→ configs/config.yaml 의 inference.animal_part_threshold 에 이 값을 넣고 test 에 고정 적용하세요.")


if __name__ == "__main__":
    main()
