"""임베딩 모듈 (명세서 §9.2-9.3, 오프라인 ④ / 온라인 ②).

함수 시그니처는 명세서 §9.2 표와 동일:
- embed_texts(texts)            : list[str] -> Tensor[N, dim] (L2 정규화, cpu)
- embed_image(img, bbox)        : PIL.Image (+bbox) -> Tensor[1, dim] (L2 정규화, cpu)
- descriptor_string(class, d)   : grounding 템플릿 "{class}, which has {desc}" (§8.3)
- build_bank(descriptors_json)  : dict -> (bank_emb[N,dim], index: list[(class_id, desc_id)])

추가(캐시):
- build_or_load_bank(...)       : 묘사문이 바뀌지 않았으면 .pt 캐시 재사용 (오프라인 산출물)
"""
from pathlib import Path

import torch
import torch.nn.functional as F

from .backbone import get_backbone
from .utils import resolve


@torch.no_grad()
def embed_texts(texts: list[str], bb=None, batch_size: int = 64) -> torch.Tensor:
    """텍스트 리스트 → 정규화 임베딩 [N, dim] (cpu).

    토크나이즈 → encode_text → L2 정규화. 정규화 후엔 내적 = 코사인 유사도 (§8.2).
    """
    bb = bb or get_backbone()
    feats = []
    for i in range(0, len(texts), batch_size):
        toks = bb.tokenizer(texts[i : i + batch_size]).to(bb.device)
        f = bb.model.encode_text(toks)
        feats.append(F.normalize(f, dim=-1).cpu())
    return torch.cat(feats, dim=0)


@torch.no_grad()
def embed_image(pil_img, bbox: list[int] | None = None, bb=None) -> torch.Tensor:
    """이미지(+선택 bbox) → 정규화 임베딩 [1, dim] (cpu).

    bbox=[x,y,w,h] 가 있으면 그 영역만 잘라(ROI) 임베딩한다 (온라인 ①→②).
    """
    bb = bb or get_backbone()
    img = pil_img.convert("RGB")
    if bbox is not None:
        x, y, w, h = bbox
        W, H = img.size
        # 이미지 경계로 클램프(잘못된 bbox 방어)
        x0, y0 = max(0, x), max(0, y)
        x1, y1 = min(W, x + w), min(H, y + h)
        if x1 <= x0 or y1 <= y0:
            raise ValueError(f"bbox {bbox} 가 이미지 {img.size} 범위를 벗어남")
        img = img.crop((x0, y0, x1, y1))
    t = bb.preprocess(img).unsqueeze(0).to(bb.device)
    f = bb.model.encode_image(t)
    return F.normalize(f, dim=-1).cpu()


def descriptor_string(class_en: str, descriptor_en: str) -> str:
    """CBD grounding 템플릿 — 묘사문을 클래스명에 조건화 (§8.3, 논문 2.3)."""
    return f"{class_en}, which has {descriptor_en}"


def bank_texts(descriptors_json: dict) -> tuple[list[str], list[tuple[str, str]]]:
    """descriptors.json → (임베딩할 텍스트 목록, index[(class_id, desc_id)])."""
    texts, index = [], []
    for class_id, c in descriptors_json.items():
        for d in c["descriptors"]:
            texts.append(descriptor_string(c["name_en"], d["text_en"]))
            index.append((class_id, d["id"]))
    return texts, index


def build_bank(descriptors_json: dict, bb=None):
    """묘사문 뱅크 임베딩 (오프라인 ④). dict -> (bank_emb[N,dim], index)."""
    texts, index = bank_texts(descriptors_json)
    return embed_texts(texts, bb=bb), index


def build_or_load_bank(descriptors_json: dict, cache_path: str | Path, bb=None):
    """캐시가 유효하면 로드, 아니면 새로 임베딩 후 저장.

    캐시 무효 조건: 묘사문 텍스트가 바뀜 또는 모델이 바뀜.
    저장 형식: {"bank_emb", "index", "texts", "model_name"}
    """
    bb = bb or get_backbone()
    texts, index = bank_texts(descriptors_json)
    cache_path = resolve(cache_path)

    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu")
        if blob.get("texts") == texts and blob.get("model_name") == bb.name:
            return blob["bank_emb"], [tuple(t) for t in blob["index"]]
        print(f"[embed] cache invalid (descriptors/model changed) → rebuild: {cache_path}")

    bank_emb = embed_texts(texts, bb=bb)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"bank_emb": bank_emb, "index": index, "texts": texts, "model_name": bb.name}, cache_path)
    print(f"[embed] bank cached: {cache_path} ({bank_emb.shape[0]} descriptors)")
    return bank_emb, index


def build_or_load_parts_bank(animal_parts_json: dict, cache_path: str | Path, bb=None):
    """동물성 미세부속 뱅크 (§6.4). 부속 묘사문은 클래스 조건화 없이 text_en 그대로 임베딩."""
    bb = bb or get_backbone()
    parts = animal_parts_json["animal_micro_parts"]
    texts = [p["text_en"] for p in parts]
    ids = [p["id"] for p in parts]
    cache_path = resolve(cache_path)

    if cache_path.exists():
        blob = torch.load(cache_path, map_location="cpu")
        if blob.get("texts") == texts and blob.get("model_name") == bb.name:
            return blob["bank_emb"], blob["index"]

    bank_emb = embed_texts(texts, bb=bb)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"bank_emb": bank_emb, "index": ids, "texts": texts, "model_name": bb.name}, cache_path)
    print(f"[embed] parts bank cached: {cache_path} ({len(ids)} parts)")
    return bank_emb, ids
