"""data/images/<class>/ 폴더 구조 → labels.csv 생성 (명세서 §6.2).

- 클래스별로 셔플 후 train/val/test 비율로 split (제로샷이므로 라벨은 평가에만 사용)
- region_bbox 는 비워둠(전체 이미지). ROI 평가가 필요하면 CSV 를 직접 수정.

사용:
  python scripts/prepare_data.py                                  # 기본 0.6/0.2/0.2
  python scripts/prepare_data.py --ratios 0 0.5 0.5               # 제로샷이면 train 0 도 합리적
  python scripts/prepare_data.py --source self-collected --license CC-BY-4.0
"""
import argparse
import csv
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images-dir", default="data/images")
    ap.add_argument("--out", default="data/labels.csv")
    ap.add_argument("--ratios", nargs=3, type=float, default=[0.6, 0.2, 0.2],
                    metavar=("TRAIN", "VAL", "TEST"))
    ap.add_argument("--source", default="self-collected")
    ap.add_argument("--license", default="self-collected")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    images_dir = PROJECT_ROOT / args.images_dir
    classes = sorted([d.name for d in images_dir.iterdir() if d.is_dir()])
    if not classes:
        raise SystemExit(f"{images_dir} 아래에 클래스 폴더가 없습니다. 먼저 이미지를 넣으세요.")

    rnd = random.Random(args.seed)
    rows = []
    for cls in classes:
        files = sorted([p for p in (images_dir / cls).iterdir() if p.suffix.lower() in EXTS])
        rnd.shuffle(files)
        n = len(files)
        n_tr = int(n * args.ratios[0])
        n_va = int(n * args.ratios[1])
        for i, p in enumerate(files):
            split = "train" if i < n_tr else ("val" if i < n_tr + n_va else "test")
            rows.append({
                "path": str(p.relative_to(PROJECT_ROOT)),
                "class": cls,
                "region_bbox": "",
                "source": args.source,
                "license": args.license,
                "split": split,
            })
        print(f"[prepare] {cls}: {n}장 (train {n_tr} / val {n_va} / test {n - n_tr - n_va})")

    out = PROJECT_ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["path", "class", "region_bbox", "source", "license", "split"])
        w.writeheader()
        w.writerows(rows)
    print(f"[prepare] labels.csv 생성 → {out} (총 {len(rows)}행)")


if __name__ == "__main__":
    main()
