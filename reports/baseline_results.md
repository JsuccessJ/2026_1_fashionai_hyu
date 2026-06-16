# Baseline Model Results

## Experimental Setup

- Dataset: `data/labels.csv` (train 70 / val 23 / test 25)
- Descriptors: fixed `descriptors/descriptors.json`
- Scoring:
  - B0: cosine similarity to class names
  - CBD: mean cosine similarity to class descriptors
- No descriptor optimization was performed per baseline model.

## Models

| Type | Model | Architecture | Weights |
|---|---|---|---|
| General | LAION OpenCLIP | ViT-B/32 | `laion2b_s34b_b79k` |
| Fashion | OpenFashionCLIP | ViT-B/32 | Official `finetuned_clip.pt` |

## Overall Accuracy

| Model | Split | B0 | CBD | Delta |
|---|---|---:|---:|---:|
| LAION OpenCLIP | Train | 57.14% | 85.71% | +28.57%p |
| LAION OpenCLIP | Validation | 56.52% | 91.30% | +34.78%p |
| LAION OpenCLIP | Test | 60.00% | **88.00%** | +28.00%p |
| OpenFashionCLIP | Train | 52.86% | 81.43% | +28.57%p |
| OpenFashionCLIP | Validation | 52.17% | 100.00% | +47.83%p |
| OpenFashionCLIP | Test | 60.00% | **84.00%** | +24.00%p |

## Test Class Recall

| Model | Method | Real leather | Vegan leather | Balanced accuracy |
|---|---|---:|---:|---:|
| LAION OpenCLIP | B0 | 16.67% | 100.00% | 58.33% |
| LAION OpenCLIP | CBD | **91.67%** | **84.62%** | **88.14%** |
| OpenFashionCLIP | B0 | 16.67% | 100.00% | 58.33% |
| OpenFashionCLIP | CBD | **91.67%** | **76.92%** | **84.29%** |

## Reproduction

```powershell
python -m src.eval --config configs/baseline_laion_clip.yaml --tag laion_clip --split test
python -m src.eval --config configs/baseline_openfashionclip.yaml --tag openfashionclip --split test
python scripts/summarize_baselines.py
```

OpenFashionCLIP checkpoint:

`outputs/models/finetuned_clip.pt`

Official release:

`https://github.com/aimagelab/open-fashion-clip/releases/download/open-fashion-clip/finetuned_clip.pt`
