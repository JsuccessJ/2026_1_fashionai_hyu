# Fashion-CBD · 설명 가능한 패션 소재 분류

> 옷 사진의 한 영역이 **진짜 가죽인지 비건(합성) 가죽인지** 판별하고,
> **무엇을 보고 그렇게 판단했는지(근거)** 와 **비건 여부·윤리등급**까지 함께 보여주는 제로샷 시스템.

Menon & Vondrick, *Visual Classification via Description from LLMs* (ICLR 2023) 의 **CBD** 방법론을
패션 소재에 적용했다. 클래스 이름과 이미지를 직접 비교하지 않고 **눈에 보이는 특징 문장(묘사문)** 과
비교하기 때문에, 판단 과정 자체가 곧 설명이 된다.

## 핵심 아이디어

- 클래스마다 시각 특징을 적은 **묘사문(descriptor)** 여러 개를 둔다. (LLM 생성 + 전문가 검수)
- 이미지와 각 묘사문을 같은 임베딩 공간에서 비교해 **코사인 유사도 φ** 를 구한다.
- 클래스 점수 = 그 클래스 묘사문들의 **φ 평균**, 가장 높은 클래스를 예측한다.

  ```
  s(c, x) = mean_{ d ∈ D(c) } φ(d, x)        ŷ = argmax_c  s(c, x)
  ```

- 학습(fine-tuning) 없이 동작(**zero-shot**). **클래스 추가 = 묘사문 추가** 만으로 확장된다.

## 주요 기능

- 🔍 **판별 페이지** — 이미지(+선택 ROI) → 예측 클래스 + 근거 묘사문(φ) + 윤리(비건/등급)
- 📐 **원리 페이지** — 모델 사용부터 전체 파이프라인까지 다이어그램으로 설명
- 패션 특화 백본 **Marqo-FashionSigLIP** (`open_clip`, 제로샷)
- 결과를 고정 **JSON 스키마**로 출력 → 대시보드와 로직 분리

## 구조

```
fashion-cbd/
├── app/dashboard.py        # Streamlit 대시보드 (판별 / 원리)
├── src/
│   ├── backbone.py         # 모델 로드 (Marqo-FashionSigLIP)
│   ├── embed.py            # 이미지·묘사문 임베딩 + 뱅크 캐시(.pt)
│   ├── score.py            # φ, s(c,x), argmax, 근거 추출
│   ├── ethics.py           # 윤리 매핑 (+ 동물성 부속 탐지)
│   ├── infer.py            # 이미지 → 결과 JSON (end-to-end)
│   └── eval.py             # B0(클래스명) vs Ours(CBD) 정확도 비교
├── descriptors/            # descriptors.json · animal_parts.json · ethics_ontology.json
├── scripts/                # prepare_data.py · tune_threshold.py
├── configs/config.yaml
└── requirements.txt
```

## 설치

```bash
pip install -r requirements.txt
```

> PyTorch 는 사용 환경의 CUDA 버전에 맞춰 설치한다. (개발 환경: Python 3.11, torch cu124)

## 사용

```bash
# 대시보드 실행
streamlit run app/dashboard.py

# CLI 추론 (이미지 1장 → 결과 JSON)
python -m src.infer --image data/images/real_leather/xxx.jpg --bbox 120,88,240,200

# 평가 (zero-shot 이므로 라벨은 평가에만 사용)
python -m src.eval --split test
```

## 묘사문 정의 예시 (`descriptors/descriptors.json`)

```json
{
  "real_leather": {
    "name_ko": "진짜 가죽", "name_en": "real leather",
    "ethics": { "vegan": false, "tier": "L1" },
    "descriptors": [
      {
        "id": "rl_001",
        "text_en": "an irregular grain pattern and natural wrinkles",
        "text_ko": "불규칙한 결 무늬와 자연스러운 주름"
      }
    ]
  }
}
```

새 클래스는 같은 형식으로 묘사문만 추가하면 된다. (재학습 불필요)

## 한계

- 표시용 `%`(SigLIP 시그모이드)는 `logit_scale` 이 커서 쉽게 포화 → 절대값이 아닌 **φ 상대 비교**로 해석한다.
- 동물성 미세부속 탐지는 임계값 미튜닝 상태라 현재 UI 에서는 숨겨 둔다 (추론·JSON 에는 포함).
- 본 시스템은 **보조 도구**이며 소재 인증서가 아니다.

## 참고

- Menon & Vondrick. *Visual Classification via Description from Large Language Models.* ICLR 2023 — https://arxiv.org/abs/2210.07183
- Marqo-FashionSigLIP — https://huggingface.co/Marqo/marqo-fashionSigLIP
