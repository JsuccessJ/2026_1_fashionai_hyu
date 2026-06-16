"""백본 모델 로더 (명세서 §5, §9.3).

입력: config.yaml 의 model 설정
출력: Backbone 번들 (model, preprocess, tokenizer, device, logit_scale, logit_bias)

- 모델은 프로세스당 1회만 로드(싱글턴).
- logit_scale 은 모델에 log 값으로 저장되어 있어 exp() 해서 보관한다 (명세서 §8.5 ⚠️).
- logit_bias 가 없는 모델(일반 CLIP)은 0.0 으로 둔다.

스모크 테스트(Phase 0):  python -m src.backbone
"""
from dataclasses import dataclass

import torch

from .utils import load_config, resolve

_BUNDLES = {}  # 모델 설정별 싱글턴 캐시


@dataclass
class Backbone:
    model: object
    preprocess: object          # PIL.Image -> Tensor[3,H,W]
    tokenizer: object           # list[str] -> Tensor[N,seq]
    device: str
    logit_scale: float          # exp() 적용 완료된 값
    logit_bias: float
    name: str


def _pick_device(spec: str) -> str:
    if spec and spec != "auto":
        return spec
    return "cuda" if torch.cuda.is_available() else "cpu"


def get_backbone(cfg: dict | None = None) -> Backbone:
    """백본 싱글턴 반환. 최초 호출 시 모델을 로드한다."""
    import open_clip  # 무거운 import 는 지연

    cfg = cfg or load_config()
    model_cfg = cfg["model"]
    name = model_cfg["name"]
    pretrained = model_cfg.get("pretrained")
    checkpoint = model_cfg.get("checkpoint")
    device = _pick_device(model_cfg.get("device", "auto"))
    cache_key = (name, pretrained, checkpoint, device)
    if cache_key in _BUNDLES:
        return _BUNDLES[cache_key]

    label = model_cfg.get("label", name)
    print(f"[backbone] loading {label} on {device} ...")
    kwargs = {"pretrained": pretrained} if pretrained else {}
    model, _, preprocess = open_clip.create_model_and_transforms(name, **kwargs)
    tokenizer = open_clip.get_tokenizer(name)

    if checkpoint:
        checkpoint_path = resolve(checkpoint)
        blob = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        state_dict = blob.get("CLIP", blob.get("state_dict", blob))
        model.load_state_dict(state_dict)

    model = model.to(device).eval()

    # SigLIP: logit_scale(log 저장) + logit_bias. 일반 CLIP: logit_bias 없음 → 0.0
    with torch.no_grad():
        if hasattr(model, "logit_scale"):
            logit_scale = model.logit_scale.exp().item()
        else:
            logit_scale = 1.0
        if getattr(model, "logit_bias", None) is not None:
            logit_bias = model.logit_bias.item()
        else:
            logit_bias = 0.0
    print(f"[backbone] logit_scale(exp)={logit_scale:.4f}, logit_bias={logit_bias:.4f}")

    model_id = label
    _BUNDLES[cache_key] = Backbone(
        model, preprocess, tokenizer, device, logit_scale, logit_bias, model_id)
    return _BUNDLES[cache_key]


def smoke_test():
    """Phase 0 완료 조건 (a): 임베딩과 코사인 유사도 숫자가 나오는지 확인 (명세서 §4)."""
    from PIL import Image
    import torch.nn.functional as F

    bb = get_backbone()

    # 임의 이미지 1장(갈색 단색) + 텍스트 2개
    img = Image.new("RGB", (336, 336), (139, 90, 43))
    texts = ["a photo of leather", "a photo of denim fabric"]

    with torch.no_grad():
        img_t = bb.preprocess(img).unsqueeze(0).to(bb.device)
        img_emb = F.normalize(bb.model.encode_image(img_t), dim=-1)
        tok = bb.tokenizer(texts).to(bb.device)
        txt_emb = F.normalize(bb.model.encode_text(tok), dim=-1)
        sims = (img_emb @ txt_emb.T).squeeze(0).cpu()

    print(f"[smoke] img_emb shape = {tuple(img_emb.shape)}")
    print(f"[smoke] txt_emb shape = {tuple(txt_emb.shape)}")
    for t, s in zip(texts, sims):
        print(f"[smoke] cos('{t}') = {s.item():.4f}")
    print("[smoke] OK — Phase 0 (a) 통과: 임베딩/유사도 숫자 확인")


if __name__ == "__main__":
    smoke_test()
