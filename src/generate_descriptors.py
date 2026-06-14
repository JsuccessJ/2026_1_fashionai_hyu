"""LLM 묘사문 초안 생성 (명세서 §7.1, 오프라인 ②).

핵심: 어떤 LLM API 든 llm_call(prompt)->str 함수만 끼우면 동작한다.
생성 결과는 초안일 뿐 — 반드시 전문가 검수(§7.2) 후 descriptors.json 에 반영한다.

3가지 사용 모드 (모두 무료):
  # A) 로컬 LLM 자동 생성 (HuggingFace 오픈 모델, 이 서버 GPU에서 직접 실행)
  python -m src.generate_descriptors --generate --classes "real leather" "vegan (synthetic) leather"

  # B) 프롬프트만 출력 → 아무 무료 웹 챗에 붙여넣기 (로컬 모델 다운로드가 부담될 때)
  python -m src.generate_descriptors --print-prompts --classes "real leather" "vegan leather"

  # C) 웹 챗 응답을 파일로 저장한 뒤 파싱 → 초안 JSON
  python -m src.generate_descriptors --parse response.txt --name "real leather"
"""
import argparse
import json
from pathlib import Path

from .utils import PROJECT_ROOT

# CBD 원 프롬프트의 소재용 변형 (§7.1, 부록 A) — 끝의 '-' 가 불릿 출력을 유도
PROMPT = """Q: What are useful visual features for distinguishing {name} in a close-up photo of a material?
A: There are several useful visual features to tell a material is {name} in a photo:
-"""


def parse_bullets(text: str) -> list[str]:
    """LLM 출력에서 '-'/'•' 불릿 줄만 골라 묘사문 후보로 만든다."""
    items = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(("-", "•")):
            item = s.lstrip("-• ").strip()
            if item:
                items.append(item)
    return items


def run(class_names: list[str], n: int = 8, llm_call=None) -> dict:
    """입력: 클래스명 리스트 → 출력: {class: [후보 묘사문 ≤ n]}.

    llm_call(prompt:str)->str : 임의 LLM API 래퍼 (temperature≈0.7 권장, CBD 동일).
    """
    if llm_call is None:
        raise ValueError("llm_call 함수가 필요합니다. CLI 의 --print-prompts/--parse 모드를 참고하세요.")
    out = {}
    for name in class_names:
        text = llm_call(PROMPT.format(name=name))
        out[name] = parse_bullets(text)[:n]
    return out


def main():
    ap = argparse.ArgumentParser(description="묘사문 초안 생성 (검수 전 초안!)")
    ap.add_argument("--generate", action="store_true",
                    help="로컬 무료 LLM(HuggingFace)으로 자동 생성")
    ap.add_argument("--model", default="Qwen/Qwen2.5-7B-Instruct",
                    help="--generate 시 HuggingFace 모델 id (가볍게: Qwen/Qwen2.5-3B-Instruct)")
    ap.add_argument("--device", default=0, help="--generate 디바이스 (cuda | cuda:0 | cpu, 기본 자동)")
    ap.add_argument("--print-prompts", action="store_true", help="클래스별 프롬프트만 출력(무료 수동 모드)")
    ap.add_argument("--classes", nargs="+", default=["real leather", "vegan (synthetic) leather"])
    ap.add_argument("--parse", default=None, help="LLM 응답 텍스트 파일을 파싱")
    ap.add_argument("--name", default=None, help="--parse 대상의 클래스명")
    ap.add_argument("--n", type=int, default=8)
    args = ap.parse_args()

    if args.generate:
        from .llm_local import make_llm_call
        llm_call = make_llm_call(args.model, device=args.device)
        drafts = run(args.classes, n=args.n, llm_call=llm_call)  # ③ run + ② parse_bullets 재사용
        draft_path = PROJECT_ROOT / "outputs" / "descriptor_drafts.json"
        existing = json.loads(draft_path.read_text(encoding="utf-8")) if draft_path.exists() else {}
        existing.update(drafts)
        draft_path.parent.mkdir(parents=True, exist_ok=True)
        draft_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        total = sum(len(v) for v in drafts.values())
        print(f"\n[draft] {len(drafts)}개 클래스, 총 {total}개 묘사문 초안 저장 → {draft_path}")
        for cls, items in drafts.items():
            print(f"  · {cls}: {len(items)}개")
        print("⚠️  초안입니다. 전문가 검수(§7.2: 비시각/중의성/중복 제거) 후 descriptors.json 에 반영하세요.")
        return

    if args.print_prompts:
        for name in args.classes:
            print(f"### class: {name}\n{PROMPT.format(name=name)}\n")
        print("# 위 프롬프트를 LLM(temperature 0.7)에 넣고, 응답을 파일로 저장한 뒤:")
        print("#   python -m src.generate_descriptors --parse <응답파일> --name \"<클래스명>\"")
        return

    if args.parse:
        if not args.name:
            ap.error("--parse 사용 시 --name 필수")
        text = Path(args.parse).read_text(encoding="utf-8")
        items = parse_bullets(text)[: args.n]
        draft_path = PROJECT_ROOT / "outputs" / "descriptor_drafts.json"
        drafts = json.loads(draft_path.read_text(encoding="utf-8")) if draft_path.exists() else {}
        drafts[args.name] = items
        draft_path.parent.mkdir(parents=True, exist_ok=True)
        draft_path.write_text(json.dumps(drafts, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[draft] {args.name}: {len(items)}개 후보 저장 → {draft_path}")
        print("⚠️  초안입니다. 전문가 검수(§7.2: 비시각/중의성/중복 제거) 후 descriptors.json 에 직접 반영하세요.")
        return

    ap.print_help()


if __name__ == "__main__":
    main()
