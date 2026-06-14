"""공통 유틸: 설정 로드, 경로 해석.

입력: configs/config.yaml
출력: dict 설정, 프로젝트 루트 기준 절대 경로
"""
from pathlib import Path
import json
import yaml

# 이 파일(src/utils.py)의 두 단계 위 = 프로젝트 루트(fashion-cbd/)
PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_config(path: str | Path | None = None) -> dict:
    """config.yaml 을 dict 로 로드한다. path 미지정 시 기본 경로 사용."""
    path = Path(path) if path else PROJECT_ROOT / "configs" / "config.yaml"
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve(p: str | Path) -> Path:
    """상대 경로를 프로젝트 루트 기준 절대 경로로 바꾼다."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def load_json(p: str | Path) -> dict:
    with open(resolve(p), encoding="utf-8") as f:
        return json.load(f)


def parse_bbox(s):
    """bbox 문자열 '[x,y,w,h]' 또는 'x,y,w,h' → [x,y,w,h] (int). 빈값이면 None."""
    if s is None:
        return None
    if isinstance(s, (list, tuple)):
        return [int(v) for v in s]
    s = str(s).strip()
    if not s or s.lower() == "nan":
        return None
    s = s.strip("[]() ")
    parts = [v for v in s.replace(";", ",").split(",") if v.strip()]
    if len(parts) != 4:
        raise ValueError(f"bbox 형식 오류: {s!r} (기대: x,y,w,h)")
    return [int(float(v)) for v in parts]
