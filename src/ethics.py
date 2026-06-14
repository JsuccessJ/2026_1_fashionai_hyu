"""윤리 매핑 + 동물성 미세부속 플래그 (명세서 §6.4-6.5, §9.3, 온라인 ④⑤)."""
import torch

from .score import to_match_pct


def flag_animal_parts(img_emb: torch.Tensor, parts_bank_emb: torch.Tensor, parts_index: list,
                      thr: float, logit_scale: float, logit_bias: float):
    """이미지 × 동물부속 묘사문 → match_pct ≥ thr 인 부속만 플래그.

    입력: 정규화 임베딩, 부속 id 리스트, 임계값(%), 시그모이드 파라미터
    출력: [{"id", "match_pct"}] (임계값 미만은 제외, 없으면 빈 리스트)
    """
    phi = (img_emb @ parts_bank_emb.T).squeeze(0)
    pct = to_match_pct(phi, logit_scale, logit_bias)
    return [
        {"id": parts_index[i], "match_pct": round(pct[i].item(), 1), "phi": round(phi[i].item(), 4)}
        for i in range(len(parts_index))
        if pct[i].item() >= thr
    ]


def map_ethics(top_class: str, flags: list, ontology: dict):
    """예측 클래스 + 부속 플래그 → {vegan, tier, reasons}.

    - 클래스 → tier → vegan 여부를 온톨로지에서 조회
    - 동물부속이 1건이라도 탐지되면 vegan=False 로 덮어씀 (보수적 판정)
    """
    tier = ontology["class_to_tier"][top_class]
    vegan = ontology["tiers"][tier]["vegan"]
    reasons = [f"{top_class} 으로 판정"]
    if flags:
        vegan = False
        reasons.append(f"동물성 미세부속 {len(flags)}건 탐지")
    return {"vegan": vegan, "tier": tier, "reasons": reasons}
