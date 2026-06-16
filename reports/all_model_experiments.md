# 전체 모델 실험 결과 및 분석

## 1. 실험 목적

본 실험의 목적은 다음 두 가지를 확인하는 것이다.

1. 클래스 이름만 사용하는 기본 zero-shot 분류보다 descriptor 기반 분류가
   더 높은 성능을 보이는가?
2. descriptor의 효과가 특정 모델에만 나타나는 것이 아니라 범용 모델과
   패션 특화 모델에서도 일관되게 나타나는가?

비교 모델은 다음과 같다.

| 구분 | 모델 | 구조 |
|---|---|---|
| 제안 모델 | Marqo-FashionSigLIP | ViT-B/16 SigLIP |
| 범용 baseline | LAION OpenCLIP | ViT-B/32 CLIP |
| 패션 특화 baseline | OpenFashionCLIP | ViT-B/32 CLIP |

## 2. B0와 CBD 정의

### 2.1 B0: 클래스 이름 기반 baseline

B0는 이미지 임베딩을 클래스 이름의 텍스트 임베딩과 직접 비교하는
기본 zero-shot 분류 방식이다.

```text
real leather
vegan (synthetic) leather
```

이미지와 두 클래스 이름 사이의 코사인 유사도를 계산하고, 유사도가 더
높은 클래스를 최종 예측으로 선택한다.

### 2.2 CBD: Classification By Description

CBD는 클래스 이름 대신 클래스별 시각적 특징 문장(descriptor)을 사용한다.

각 descriptor와 이미지 사이의 코사인 유사도 `φ(d, x)`를 계산한 후,
클래스에 속한 descriptor 점수의 평균을 클래스 점수로 사용한다.

```text
s(c, x) = mean { φ(d, x) | d ∈ D(c) }
prediction = argmax_c s(c, x)
```

따라서 `CBD 정확도 - B0 정확도`는 descriptor 사용으로 얻은 성능 향상을
의미한다.

## 3. 데이터와 평가 지표

| 분할 | 이미지 수 |
|---|---:|
| Train | 70 |
| Validation | 23 |
| Test | 25 |
| 전체 | 118 |

사용 지표:

- Accuracy: 전체 이미지 중 정답으로 분류한 비율
- Class Recall: 클래스별 이미지 중 해당 클래스를 맞힌 비율
- Balanced Accuracy: 진짜 가죽 recall과 비건 가죽 recall의 평균
- 개선 폭: `CBD Accuracy - B0 Accuracy`, 단위 `%p`

Test는 25장이므로 이미지 한 장이 정확도 4%p에 해당한다.

## 4. Descriptor 실험 정책

### 4.1 실험 A: 공통 descriptor

모든 모델에 Marqo-FashionSigLIP의 train/validation에서 선정한 동일한
`descriptors/descriptors.json`을 적용했다.

이 실험은 descriptor가 다른 백본에도 전이되는지를 확인하며, 모델 간
공정 비교에 사용한다.

### 4.2 실험 B: 모델별 descriptor

각 모델의 임베딩 공간에 맞춰 descriptor 조합을 별도로 선정했다.

| 항목 | 설정 |
|---|---|
| 선택 데이터 | Train + Validation 93장 |
| Test 사용 | 사용하지 않음 |
| Fold seed | 3개 |
| 반복 | seed별 8회 |
| Fold | 5-fold |
| 내부 검증 fold | 총 120개 |
| 탐색 조합 | 모델당 약 300만 개 |

모델별 descriptor 파일:

- Marqo-FashionSigLIP: `descriptors/descriptors.json`
- LAION OpenCLIP: `descriptors/descriptors_laion_clip.json`
- OpenFashionCLIP: `descriptors/descriptors_openfashionclip.json`

## 5. 핵심 결과: Test B0 대 CBD

### 5.1 공통 descriptor 결과

동일한 descriptor를 모든 모델에 적용한 공정 비교 결과이다.

| 모델 | B0 정답 | B0 정확도 | CBD 정답 | CBD 정확도 | 개선 |
|---|---:|---:|---:|---:|---:|
| Marqo-FashionSigLIP | 17/25 | 68.00% | 22/25 | **88.00%** | **+20.00%p** |
| LAION OpenCLIP | 15/25 | 60.00% | 22/25 | **88.00%** | **+28.00%p** |
| OpenFashionCLIP | 15/25 | 60.00% | 21/25 | **84.00%** | **+24.00%p** |

세 모델 모두 CBD가 B0보다 높았다. 따라서 descriptor의 효과가 특정
백본에만 한정되지 않고 범용 CLIP과 패션 특화 CLIP에도 전이됐다고
해석할 수 있다.

### 5.2 모델별 descriptor 결과

각 모델의 train/validation 임베딩에 맞춰 별도로 선정한 descriptor 결과다.

| 모델 | B0 정답 | B0 정확도 | CBD 정답 | CBD 정확도 | 개선 |
|---|---:|---:|---:|---:|---:|
| Marqo-FashionSigLIP | 17/25 | 68.00% | 22/25 | **88.00%** | **+20.00%p** |
| LAION OpenCLIP | 15/25 | 60.00% | 25/25 | **100.00%** | **+40.00%p** |
| OpenFashionCLIP | 15/25 | 60.00% | 21/25 | **84.00%** | **+24.00%p** |

LAION OpenCLIP은 모델별 descriptor 적용 시 공통 descriptor 88%에서
100%로 추가 개선됐다. OpenFashionCLIP은 전체 정확도는 84%로 동일했지만
클래스별 오류 분포가 달라졌다.

## 6. Train / Validation / Test 전체 결과

### 6.1 Marqo-FashionSigLIP

| Split | B0 | CBD | 개선 |
|---|---:|---:|---:|
| Train | 72.86% | **94.29%** | +21.43%p |
| Validation | 65.22% | **95.65%** | +30.43%p |
| Test | 68.00% | **88.00%** | +20.00%p |

### 6.2 LAION OpenCLIP

| Split | B0 | 공통 CBD | 모델별 CBD |
|---|---:|---:|---:|
| Train | 57.14% | 85.71% | **94.29%** |
| Validation | 56.52% | 91.30% | **95.65%** |
| Test | 60.00% | 88.00% | **100.00%** |

### 6.3 OpenFashionCLIP

| Split | B0 | 공통 CBD | 모델별 CBD |
|---|---:|---:|---:|
| Train | 52.86% | 81.43% | **88.57%** |
| Validation | 52.17% | **100.00%** | **100.00%** |
| Test | 60.00% | **84.00%** | **84.00%** |

## 7. Test 클래스별 결과

### 7.1 B0와 공통 CBD

| 모델 | 방식 | 진짜 가죽 Recall | 비건 가죽 Recall | Balanced Accuracy |
|---|---|---:|---:|---:|
| Marqo-FashionSigLIP | B0 | 83.33% | 53.85% | 68.59% |
| Marqo-FashionSigLIP | CBD | 83.33% | **92.31%** | **87.82%** |
| LAION OpenCLIP | B0 | 16.67% | 100.00% | 58.33% |
| LAION OpenCLIP | CBD | **91.67%** | 84.62% | **88.14%** |
| OpenFashionCLIP | B0 | 16.67% | 100.00% | 58.33% |
| OpenFashionCLIP | CBD | **91.67%** | 76.92% | **84.29%** |

B0는 모델에 따라 한쪽 클래스로 예측이 치우쳤다. LAION OpenCLIP과
OpenFashionCLIP의 B0는 비건 가죽 recall이 100%였지만 진짜 가죽 recall은
16.67%에 불과했다. CBD 적용 후 진짜 가죽 recall이 두 모델 모두 91.67%로
상승하면서 클래스 편향이 크게 줄었다.

### 7.2 모델별 CBD

| 모델 | 진짜 가죽 Recall | 비건 가죽 Recall | Balanced Accuracy |
|---|---:|---:|---:|
| Marqo-FashionSigLIP | 83.33% | 92.31% | 87.82% |
| LAION OpenCLIP | **100.00%** | **100.00%** | **100.00%** |
| OpenFashionCLIP | **100.00%** | 69.23% | 84.62% |

OpenFashionCLIP은 모델별 descriptor에서 진짜 가죽 recall이 91.67%에서
100%로 상승했지만 비건 가죽 recall은 76.92%에서 69.23%로 하락했다.
전체 정확도가 동일한 이유는 두 클래스 사이에서 오분류 위치가 이동했기
때문이다.

## 8. 모델별 Descriptor

### 8.1 Marqo-FashionSigLIP

진짜 가죽:

1. 가죽 표면의 유기적으로 갈라지는 주름선
2. 결에 나타나는 작은 흠과 불균일한 흔적
3. 모공과 미세 주름망이 보이는 천연 가죽 결

비건 가죽:

1. 자연 모공이 보이지 않는 매끈하게 코팅된 표면
2. 자연스러운 변화가 거의 없는 완전히 균일한 색상
3. 넓은 반사광이 나타나는 비닐 같은 광택 표면
4. 선명한 인공 반사광이 보이는 깨끗한 코팅 표면

### 8.2 LAION OpenCLIP

진짜 가죽:

1. 깊이가 고르지 않은 자연스러운 주름과 접힘
2. 둥근 접힘이 있는 유연하고 주름진 원피 표면
3. 표면 거칠기와 결 방향의 무작위 변화

비건 가죽:

1. 자연 모공이 보이지 않는 매끈하게 코팅된 표면
2. 플라스틱처럼 보이는 인공적인 광택 코팅
3. 합성 표면에 일정한 간격으로 찍힌 돌기
4. 넓은 반사광이 나타나는 비닐 같은 광택 표면

### 8.3 OpenFashionCLIP

진짜 가죽:

1. 불규칙한 셀 형태의 자연스러운 오돌토돌한 표면
2. 조밀하지만 미세하게 불규칙한 결
3. 표면 거칠기와 결 방향의 무작위 변화

비건 가죽:

1. 자연스러운 변화가 거의 없는 완전히 균일한 색상
2. 공산품처럼 보이는 미끄럽고 반짝이는 표면
3. 선명한 인공 반사광이 보이는 깨끗한 코팅 표면

## 9. 종합 분석

### 9.1 Descriptor의 모델 독립적 효과

공통 descriptor 실험에서 Marqo-FashionSigLIP, LAION OpenCLIP,
OpenFashionCLIP 모두 B0 대비 20~28%p의 Test 정확도 향상을 보였다.

따라서 본 실험 범위에서는 다음과 같이 결론 내릴 수 있다.

> 시각적 descriptor를 사용하는 CBD 분류는 클래스 이름만 사용하는
> zero-shot baseline보다 높은 성능을 보였으며, 이 효과는 서로 다른
> vision-language 백본에서 일관되게 관찰됐다.

### 9.2 정확도뿐 아니라 클래스 균형도 개선

LAION OpenCLIP과 OpenFashionCLIP의 B0는 진짜 가죽 recall이 16.67%로,
비건 가죽 예측에 강하게 치우쳤다. 공통 CBD 적용 후 진짜 가죽 recall은
각각 91.67%로 증가했다.

즉 descriptor는 전체 정확도를 높였을 뿐 아니라 클래스 이름만 사용할 때
발생한 예측 편향도 완화했다.

### 9.3 공통 descriptor와 모델별 descriptor의 역할

- 공통 descriptor 결과는 같은 입력 문장을 사용하므로 모델 간 비교와
  descriptor 전이성 분석에 적합하다.
- 모델별 descriptor 결과는 각 임베딩 공간에서 얻을 수 있는 최선 성능을
  보여주는 ablation이다.
- 모델별 descriptor 결과만으로 모델 우열을 비교하면 각 모델에 사용한
  텍스트 입력이 다르므로 공정한 직접 비교가 아니다.

### 9.4 패션 특화 모델이 항상 우수하지는 않음

OpenFashionCLIP은 패션 도메인 모델이지만 현재 가죽 소재 분류에서는
범용 LAION OpenCLIP보다 낮은 Test 정확도를 기록했다.

이는 패션 도메인 사전학습이 모든 세부 소재 구분에서 자동으로 우위를
보장하지 않으며, 학습 데이터의 구성과 descriptor-임베딩 정렬이 중요함을
보여준다.

## 10. 한계

1. Test 데이터가 25장으로 작으며 이미지 한 장이 정확도 4%p에 해당한다.
2. LAION OpenCLIP의 100% 결과는 25장 모두를 맞힌 결과일 뿐, 실제 환경의
   일반화 정확도가 100%라는 의미는 아니다.
3. 현재 데이터는 촬영 조건, 색상, 질감 분포가 제한적일 수 있다.
4. 모델별 descriptor는 train/validation에서 선택했지만 반복 탐색으로 인해
   개발 데이터에 과적합될 가능성이 있다.
5. 실제 일반화 성능 확인을 위해 별도의 신규 외부 test set이 필요하다.

## 11. 최종 결론

가장 직접적으로 뒷받침되는 결과는 공통 descriptor 실험이다.

| 모델 | B0 Test | 공통 CBD Test | 개선 |
|---|---:|---:|---:|
| Marqo-FashionSigLIP | 68.00% | 88.00% | +20.00%p |
| LAION OpenCLIP | 60.00% | 88.00% | +28.00%p |
| OpenFashionCLIP | 60.00% | 84.00% | +24.00%p |

세 모델 모두 descriptor 사용 후 성능이 향상됐다. 따라서 현재 데이터와
실험 조건에서는 **CBD가 특정 모델에 종속되지 않고 다양한 백본에서
zero-shot 소재 분류 성능과 클래스 균형을 개선했다**고 정리할 수 있다.

모델별 descriptor 최적화에서는 LAION OpenCLIP이 100%로 가장 높았지만,
작은 Test 규모를 고려해 신규 외부 데이터로 재검증해야 한다.
