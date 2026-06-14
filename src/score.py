"""점수 계산 모듈 (명세서 §8, 온라인 ③④).

핵심 수식 (CBD 식 1, 2):
    s(c, x) = (1 / |D(c)|) · Σ_{d ∈ D(c)} φ(d, x)
    prediction = argmax_c s(c, x)

- φ 는 구현상 코사인 유사도 (§8.2 — 논문 본문 표기는 log probability지만 구현 기준).
- argmax 는 raw φ 평균으로, 표시용 % 는 별도 시그모이드 변환 (§8.5).
"""
import torch


def score_image(img_emb: torch.Tensor, bank_emb: torch.Tensor, index: list):
    """이미지 임베딩 × 묘사문 뱅크 → (phi[N], per_class).

    - phi[i] = 이미지와 i번째 묘사문의 코사인 유사도 (둘 다 정규화 → 내적이 곧 코사인)
    - per_class[c] = c 에 속한 묘사문 phi 들의 평균 = s(c, x)
    """
    phi = (img_emb @ bank_emb.T).squeeze(0)  # [N]
    per_class: dict[str, float] = {}
    for cls in {c for c, _ in index}:
        ids = [i for i, (c, _) in enumerate(index) if c == cls]
        per_class[cls] = phi[ids].mean().item()  # s(c,x) = 평균 (mean > max, 논문 Table 3)
    return phi, per_class


def predict(per_class: dict):
    """클래스 점수 dict → (top_class, ranking 내림차순)."""
    ranked = sorted(per_class.items(), key=lambda kv: kv[1], reverse=True)
    return ranked[0][0], ranked


def to_match_pct(phi: torch.Tensor, logit_scale: float, logit_bias: float) -> torch.Tensor:
    """표시용 % 변환 (§8.5): sigmoid(logit_scale·φ + logit_bias) × 100.

    ⚠️ 사람용 표시값일 뿐, 절대 확률이 아니다. argmax 는 raw φ 평균 기준 (§13.5).
    logit_scale 은 Backbone 로드 시 이미 exp() 적용된 값을 받는다.
    """
    logit = phi * logit_scale + logit_bias
    return torch.sigmoid(logit) * 100


def explain(phi: torch.Tensor, index: list, top_class: str, k: int = 3):
    """예측 클래스의 상위 근거 묘사문 k개 추출 (온라인 ④ → evidence)."""
    rows = [(i, c, did) for i, (c, did) in enumerate(index)]
    pos = sorted([r for r in rows if r[1] == top_class], key=lambda r: phi[r[0]], reverse=True)[:k]
    return [{"index": i, "class": c, "desc_id": did, "phi": phi[i].item()} for i, c, did in pos]


def contrastive_evidence(phi: torch.Tensor, index: list, runner_up: str, k: int = 1):
    """차순위 클래스의 대표(최고 φ) 묘사문 — '이건 이만큼밖에 안 맞았다' 대조 근거 (§10.3 예시)."""
    rows = [(i, c, did) for i, (c, did) in enumerate(index)]
    neg = sorted([r for r in rows if r[1] == runner_up], key=lambda r: phi[r[0]], reverse=True)[:k]
    return [{"index": i, "class": c, "desc_id": did, "phi": phi[i].item()} for i, c, did in neg]
