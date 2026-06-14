"""로컬 무료 LLM(HuggingFace)으로 묘사문 자동 생성 (명세서 §7.1, 오프라인 ②).

⚠️ 유료 API 미사용. HuggingFace에서 받은 오픈 모델을 이 서버 GPU에서 직접 돌린다(비용 0).
   인터넷은 '모델 가중치 다운로드(최초 1회, 캐시됨)'에만 쓰인다.

기본 모델: Qwen/Qwen2.5-7B-Instruct  (Apache-2.0, 게이트 없음, ~15GB)
가벼운 대안: Qwen/Qwen2.5-3B-Instruct (~6GB), Qwen/Qwen2.5-0.5B-Instruct (~1GB, 테스트용)

이 모듈은 generate_descriptors.run() 의 llm_call 구멍에 끼울
  llm_call(prompt:str) -> str
클로저를 만들어 준다. 즉 기존 파이프라인(프롬프트→LLM→parse_bullets)을 그대로 재사용한다.

입력:  CBD 프롬프트 문자열(클래스명이 채워진)
출력:  LLM이 생성한 답변 텍스트(불릿 리스트) → 상위 parse_bullets 가 묘사문으로 파싱
"""
import torch

# model_name -> (model, tokenizer, device) 싱글턴 캐시 (재호출 시 재로딩 방지)
_CACHE: dict = {}

# 생성 품질·검수 기준을 미리 주입하는 시스템 지시 (CBD 실패유형 1차 차단)
SYSTEM = (
    "You are a materials expert helping build an explainable visual classifier. "
    "When asked for features of a material, reply ONLY with a bullet list. "
    "Each line starts with '- ' and names ONE short, VISUALLY observable feature "
    "(no smell, no touch, no price, no brand). Prefer features that DISTINGUISH the "
    "material from visually similar ones. No introduction, no explanation, no closing remark."
)


def get_llm(model_name: str, device: str | None = None, dtype=None):
    """HF 모델·토크나이저를 1회 로드해 캐시. 반환: (model, tokenizer, device)."""
    if model_name in _CACHE:
        return _CACHE[model_name]
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = dtype or (torch.bfloat16 if device.startswith("cuda") else torch.float32)
    print(f"[llm-local] loading {model_name} on {device} ({dtype}) ... (최초 1회 다운로드)")

    tok = AutoTokenizer.from_pretrained(model_name)
    # transformers 버전에 따라 dtype 인자명이 다름(dtype / torch_dtype) → 둘 다 시도
    try:
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=dtype)
    model = model.to(device).eval()

    _CACHE[model_name] = (model, tok, device)
    print("[llm-local] loaded.")
    return _CACHE[model_name]


def make_llm_call(model_name: str = "Qwen/Qwen2.5-7B-Instruct",
                  device: str | None = None,
                  temperature: float = 0.7,
                  max_new_tokens: int = 256):
    """generate_descriptors.run(..., llm_call=...) 에 끼울 llm_call 클로저를 만든다.

    temperature=0.7 은 CBD 와 동일. 반환된 함수는 prompt(str)를 받아 생성 텍스트(str)를 돌려준다.
    """
    model, tok, dev = get_llm(model_name, device)

    def llm_call(prompt: str) -> str:
        # 채팅 형식으로 감싸기: 시스템 지시 + CBD 프롬프트(사용자 메시지)
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": prompt},
        ]
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tok(text, return_tensors="pt").to(dev)
        with torch.inference_mode():
            out = model.generate(
                **inputs,
                do_sample=True,
                temperature=temperature,
                top_p=0.9,
                max_new_tokens=max_new_tokens,
                pad_token_id=tok.eos_token_id,
            )
        # 새로 생성된 토큰만 잘라 디코드 (입력 프롬프트 부분 제외)
        gen_ids = out[0][inputs["input_ids"].shape[1]:]
        return tok.decode(gen_ids, skip_special_tokens=True)

    return llm_call
