"""End-to-end 추론 (명세서 §9.2 infer.infer, 출력 계약 §10).

입력: 이미지(+선택 bbox)
출력: 결과 JSON — input / prediction / ranking / evidence / animal_parts_flags / ethics

CLI:
  python -m src.infer --image data/images/real_leather/xxx.jpg
  python -m src.infer --image xxx.jpg --bbox 120,88,240,200 --out outputs/results/r.json
"""
import argparse
import json
from pathlib import Path

from PIL import Image

from .backbone import get_backbone
from .embed import build_or_load_bank, build_or_load_parts_bank, embed_image
from .ethics import flag_animal_parts, map_ethics
from .score import contrastive_evidence, explain, predict, score_image, to_match_pct
from .utils import load_config, load_json, parse_bbox, resolve


class FashionCBD:
    """파이프라인 객체 — 모델·뱅크를 1회 로드하고 infer() 를 반복 호출한다."""

    def __init__(self, config_path=None):
        self.cfg = load_config(config_path)
        self.bb = get_backbone(self.cfg)

        # 오프라인 산출물 로드 (§3.2): 묘사문 뱅크 + 동물부속 뱅크 + 온톨로지
        self.descriptors = load_json(self.cfg["paths"]["descriptors"])
        self.animal_parts = load_json(self.cfg["paths"]["animal_parts"])
        self.ontology = load_json(self.cfg["paths"]["ethics_ontology"])

        self.bank_emb, self.index = build_or_load_bank(
            self.descriptors, self.cfg["paths"]["text_embeddings_cache"], self.bb)
        self.parts_emb, self.parts_index = build_or_load_parts_bank(
            self.animal_parts, self.cfg["paths"]["parts_embeddings_cache"], self.bb)

        # desc_id → 묘사문 메타(text_ko 등) 빠른 조회용
        self._desc_meta = {
            d["id"]: {**d, "class_id": cid}
            for cid, c in self.descriptors.items() for d in c["descriptors"]
        }
        self._parts_meta = {p["id"]: p for p in self.animal_parts["animal_micro_parts"]}

    def infer(self, img: Image.Image, bbox=None, image_id: str = "uploaded") -> dict:
        """이미지 1장 → 결과 JSON (§10). 온라인 ①~⑥ 전 단계."""
        icfg = self.cfg["inference"]
        if icfg.get("require_region") and bbox is None:
            raise ValueError("require_region=true: 관심영역(bbox)을 지정해야 합니다")

        # ② 이미지 임베딩 (bbox 있으면 ROI 크롭)
        img_emb = embed_image(img, bbox=bbox, bb=self.bb)

        # ③ φ 계산 · 클래스별 평균 → ④ argmax
        phi, per_class = score_image(img_emb, self.bank_emb, self.index)
        top_class, ranking = predict(per_class)

        # ④ 근거 추출: 예측 클래스 상위 k + (옵션) 차순위 클래스 대조 1개
        ev_rows = explain(phi, self.index, top_class, k=icfg["evidence_top_k"])
        if icfg.get("include_contrastive") and len(ranking) > 1:
            ev_rows += contrastive_evidence(phi, self.index, runner_up=ranking[1][0], k=1)

        pct = to_match_pct(phi, self.bb.logit_scale, self.bb.logit_bias)
        evidence = []
        for r in ev_rows:
            meta = self._desc_meta[r["desc_id"]]
            evidence.append({
                "text_ko": meta["text_ko"],
                "text_en": meta["text_en"],
                "match_pct": int(round(pct[r["index"]].item())),
                "phi": round(r["phi"], 4),
                "class": r["class"],
                # evidence 안에서의 역할: 예측 클래스 묘사문=positive, 차순위 클래스=contrastive (§10.3)
                "polarity": "positive" if r["class"] == top_class else "contrastive",
            })

        # ④ 동물부속 플래그 (클래스와 무관하게 교차 검사, §6.4)
        flags_raw = flag_animal_parts(
            img_emb, self.parts_emb, self.parts_index,
            thr=icfg["animal_part_threshold"],
            logit_scale=self.bb.logit_scale, logit_bias=self.bb.logit_bias)
        flags = []
        for f in flags_raw:
            meta = self._parts_meta[f["id"]]
            flags.append({
                "id": f["id"],
                "name_ko": meta["name_ko"],
                "match_pct": f["match_pct"],
                "phi": f["phi"],
                "location_hint": meta["location_hint"],
                "tier": meta["tier"],
            })

        # ⑤ 윤리 매핑
        ethics = map_ethics(top_class, flags, self.ontology)

        # 전체 묘사문 φ 를 내림차순으로 (대시보드 '전부 나열'용 — 막대·% 없이 φ 숫자만 표시)
        descriptor_scores = sorted(
            [{
                "class": cid,
                "desc_id": did,
                "text_ko": self._desc_meta[did]["text_ko"],
                "text_en": self._desc_meta[did]["text_en"],
                "phi": round(phi[i].item(), 4),
            } for i, (cid, did) in enumerate(self.index)],
            key=lambda d: d["phi"], reverse=True,
        )

        # ⑥ 결과 JSON (출력 계약 §10 — 대시보드와의 계약서)
        return {
            "input": {
                "image_id": image_id,
                "region_bbox": bbox if bbox is not None else [],
                "query": "이 영역의 소재는 무엇인가?",  # anti-shortcut: 비건 직접 질의 금지 (§1.5)
            },
            "prediction": {
                "class_id": top_class,
                "name_ko": self.descriptors[top_class]["name_ko"],
                "score": round(per_class[top_class], 4),
            },
            "ranking": [{"class": c, "score": round(s, 4)} for c, s in ranking],
            "evidence": evidence,
            "descriptor_scores": descriptor_scores,
            "animal_parts_flags": flags,
            "ethics": ethics,
        }


_PIPELINE = None


def infer(img: Image.Image, bbox=None) -> dict:
    """명세서 §9.2 시그니처의 모듈 레벨 편의 함수 (파이프라인 싱글턴 사용)."""
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = FashionCBD()
    return _PIPELINE.infer(img, bbox=bbox)


def main():
    ap = argparse.ArgumentParser(description="이미지 1장 → 결과 JSON (명세서 §10)")
    ap.add_argument("--image", required=True, help="이미지 경로")
    ap.add_argument("--bbox", default=None, help="관심영역 x,y,w,h (생략 시 전체)")
    ap.add_argument("--config", default=None, help="config.yaml 경로 (기본: configs/config.yaml)")
    ap.add_argument("--out", default=None, help="결과 JSON 저장 경로 (생략 시 stdout)")
    args = ap.parse_args()

    pipe = FashionCBD(args.config)
    img_path = resolve(args.image)
    img = Image.open(img_path)
    result = pipe.infer(img, bbox=parse_bbox(args.bbox), image_id=Path(img_path).stem)

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        out = resolve(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
        print(f"[infer] saved → {out}")
    print(text)


if __name__ == "__main__":
    main()
