"""파이프라인 검증용 합성 샘플 이미지 생성기.

⚠️⚠️ 경고: 이 스크립트가 만드는 이미지는 **진짜 가죽/비건 가죽 사진이 아니다**.
파이프라인(임베딩→점수→JSON→대시보드)이 끝까지 도는지 확인하는 용도일 뿐이며,
여기서 나온 정확도는 아무 의미가 없다. 실제 평가는 반드시 실데이터로 한다 (명세서 §6.1).

- real_leather  흉내: 불규칙 얼룩 + 주름선 + 모공 점 (가죽의 '불규칙성' 묘사문과 대응)
- vegan_leather 흉내: 균일 색 + 반복 엠보싱 격자 + 인공 광택 띠 ('균일성' 묘사문과 대응)

사용: python scripts/make_sample_data.py --per-class 12
"""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

SIZE = 512


def lowfreq_noise(rng, size, cells, amp):
    """저주파 노이즈 [size,size]: 작은 난수 그리드를 확대 → 얼룩덜룩한 색 변화."""
    small = (rng.rand(cells, cells) - 0.5) * 2 * amp
    img = Image.fromarray(((small + 1) * 127.5).astype(np.uint8)).resize((size, size), Image.BILINEAR)
    return (np.asarray(img).astype(np.float32) / 127.5) - 1.0


def make_real_leather_like(rng, rnd):
    """불규칙 결·주름·모공 흉내 (합성)."""
    base = np.array([120 + rnd.randint(-20, 20), 78 + rnd.randint(-15, 15), 40 + rnd.randint(-10, 10)],
                    dtype=np.float32)
    noise = lowfreq_noise(rng, SIZE, cells=rnd.randint(6, 12), amp=0.35)   # 큰 얼룩
    fine = lowfreq_noise(rng, SIZE, cells=64, amp=0.10)                    # 잔 텍스처
    arr = base[None, None, :] * (1 + 0.5 * noise + 0.3 * fine)[:, :, None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))

    draw = ImageDraw.Draw(img)
    # 주름: 불규칙하게 꺾이는 어두운 선
    for _ in range(rnd.randint(8, 16)):
        x, y = rnd.randint(0, SIZE), rnd.randint(0, SIZE)
        pts = [(x, y)]
        for _ in range(rnd.randint(4, 9)):
            x += rnd.randint(-90, 90)
            y += rnd.randint(-60, 60)
            pts.append((x, y))
        shade = rnd.randint(30, 70)
        draw.line(pts, fill=(shade, shade // 2 + 10, 10), width=rnd.randint(1, 3))
    # 모공: 작은 어두운 점
    for _ in range(rnd.randint(250, 500)):
        x, y = rnd.randint(0, SIZE - 2), rnd.randint(0, SIZE - 2)
        r = rnd.choice([1, 1, 2])
        draw.ellipse([x, y, x + r, y + r], fill=(60, 38, 18))
    return img.filter(ImageFilter.GaussianBlur(0.6))


def make_vegan_leather_like(rng, rnd):
    """균일 엠보싱 격자·인공 광택 흉내 (합성)."""
    base = np.array([70 + rnd.randint(-10, 10), 60 + rnd.randint(-10, 10), 95 + rnd.randint(-10, 10)],
                    dtype=np.float32)
    yy, xx = np.mgrid[0:SIZE, 0:SIZE].astype(np.float32)
    period = rnd.choice([14, 18, 22])
    # 완전히 규칙적인 격자 엠보싱
    emboss = 0.12 * (np.sin(2 * np.pi * xx / period) + np.sin(2 * np.pi * yy / period))
    # 대각선 인공 광택 띠
    gloss = 0.35 * np.exp(-((xx + yy - rnd.randint(300, 700)) ** 2) / (2 * 120.0 ** 2))
    arr = base[None, None, :] * (1 + emboss + gloss)[:, :, None]
    img = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    return img.filter(ImageFilter.GaussianBlur(0.4))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=12)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print("=" * 70)
    print("⚠️  합성 샘플 데이터 생성 — 파이프라인 검증 전용. 실데이터가 아님!")
    print("    여기서 나오는 정확도 수치는 아무 의미가 없습니다 (명세서 §6.1 참고).")
    print("=" * 70)

    rng = np.random.RandomState(args.seed)
    rnd = random.Random(args.seed)
    makers = {"real_leather": make_real_leather_like, "vegan_leather": make_vegan_leather_like}

    for cls, fn in makers.items():
        out_dir = PROJECT_ROOT / "data" / "images" / cls
        out_dir.mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            img = fn(rng, rnd)
            p = out_dir / f"synth_{i:03d}.jpg"
            img.save(p, quality=92)
        print(f"[sample] {cls}: {args.per_class}장 → {out_dir}")

    print("\n다음 단계: python scripts/prepare_data.py --source synthetic --license pipeline-test-only")


if __name__ == "__main__":
    main()
