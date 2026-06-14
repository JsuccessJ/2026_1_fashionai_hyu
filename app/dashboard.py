"""설명 가능한 패션 소재 분류 대시보드 (명세서 §11, 발표자료 16p 레이아웃).

멀티페이지:
  - 🔍 판별 : 이미지 업로드 → 소재 분류 + 근거(묘사문 φ) + 윤리 (기존 기능 그대로)
  - 📐 원리 : 모델 사용부터 전체 파이프라인까지 프로세스 다이어그램으로 설명

스타일: 다크 글래스모피즘.
  - 동물성 미세부속 탐지는 화면에 표시하지 않음(추론은 그대로 수행, JSON 에는 포함).
  - 진짜 가죽(앰버) vs 비건 가죽(에메랄드) 을 글자색/칩 색으로 구분.

실행:
  /home/user/anaconda3/envs/fashioncbd/bin/streamlit run app/dashboard.py
"""
import html
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from PIL import Image, ImageDraw

from src.infer import FashionCBD

st.set_page_config(page_title="Fashion-CBD · 설명 가능한 소재 분류",
                   page_icon="🧵", layout="wide", initial_sidebar_state="expanded")

# ════════════════════════════ 스타일 (CSS) ════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=Space+Grotesk:wght@500;600;700&family=JetBrains+Mono:wght@500;700&display=swap');

:root{
  --bg:#0a0b14; --txt:#e8eaf2; --muted:#9aa0b4;
  --glass:rgba(255,255,255,.045); --glass-brd:rgba(255,255,255,.09);
  --acc1:#8b5cf6; --acc2:#22d3ee;
}

[data-testid="stAppViewContainer"]{
  background:
    radial-gradient(900px 480px at 12% -8%, rgba(139,92,246,.18), transparent 60%),
    radial-gradient(900px 480px at 95% -5%, rgba(34,211,238,.14), transparent 60%),
    var(--bg);
}
.stApp{ color:var(--txt); }
html, body, [class*="css"]{ font-family:'Inter','Pretendard',sans-serif; }
h1,h2,h3,h4{ font-family:'Space Grotesk','Inter',sans-serif; letter-spacing:-.3px; }

/* 헤더는 고정 overlay 바 — 높이를 0으로 죽이면 사이드바 펼치기(▶) 버튼까지 사라진다.
   배경만 투명하게 두고, 불필요한 메뉴/툴바/푸터만 숨긴다. */
[data-testid="stHeader"]{ background:transparent; }
#MainMenu, footer, [data-testid="stToolbar"]{ visibility:hidden; }
/* 사이드바 접기/펼치기 토글은 어떤 상태에서도 항상 보이게 (안 보이는 버그 방지) */
[data-testid="stSidebarCollapseButton"], [data-testid="stSidebarCollapsedControl"],
[data-testid="stExpandSidebarButton"], [data-testid="stBaseButton-headerNoPadding"]{
  visibility:visible !important; opacity:1 !important; height:auto !important; z-index:1000;
}
.block-container{ padding-top:.5rem; padding-bottom:1rem; max-width:1600px; }

[data-testid="stSidebar"]{
  background:linear-gradient(180deg, rgba(20,23,40,.92), rgba(10,11,20,.92));
  border-right:1px solid var(--glass-brd);
}
[data-testid="stSidebar"] .block-container{ padding-top:1rem; }

[data-testid="stColumn"]{
  background:var(--glass); border:1px solid var(--glass-brd); border-radius:18px;
  padding:14px 16px 8px;
  backdrop-filter:blur(14px); -webkit-backdrop-filter:blur(14px);
  box-shadow:0 10px 36px rgba(0,0,0,.45);
}
[data-testid="stImage"] img{ border-radius:12px; box-shadow:0 8px 22px rgba(0,0,0,.5); }

[data-testid="stExpander"]{
  border:1px solid var(--glass-brd) !important; border-radius:12px !important;
  background:rgba(255,255,255,.025); overflow:hidden; margin-bottom:8px;
}
[data-testid="stExpander"] summary{ font-weight:700; font-size:1.05rem; }

/* graphviz 다이어그램 카드 */
[data-testid="stGraphVizChart"]{
  background:rgba(255,255,255,.03); border:1px solid var(--glass-brd);
  border-radius:14px; padding:10px; box-shadow:0 10px 30px rgba(0,0,0,.4);
  text-align:center; margin:2px 0;
}
/* 가로(LR) 다이어그램 — 폭을 꽉 채우고 높이는 안전 상한만 둠 (한눈에) */
[data-testid="stGraphVizChart"] svg{
  width:auto !important; height:auto !important; max-width:100%; max-height:46vh;
}

.hero{
  border-radius:18px; padding:16px 24px; margin-bottom:10px;
  background:linear-gradient(120deg, rgba(139,92,246,.16), rgba(34,211,238,.10));
  border:1px solid var(--glass-brd); backdrop-filter:blur(10px);
  box-shadow:0 10px 32px rgba(0,0,0,.4);
}
.hero h1{
  margin:0; font-size:2.9rem; font-weight:800; line-height:1.05;
  background:linear-gradient(100deg,#c4b5fd,#67e8f9 55%,#a7f3d0);
  -webkit-background-clip:text; background-clip:text; -webkit-text-fill-color:transparent;
}
.hero .sub{ color:var(--muted); margin-top:4px; font-size:1.05rem; }
.pill{
  display:inline-flex; align-items:center; gap:6px; margin:8px 7px 0 0;
  padding:5px 13px; border-radius:999px; font-size:.86rem; font-weight:600;
  background:rgba(255,255,255,.06); border:1px solid var(--glass-brd); color:#cdd2e4;
}

.panel-tag{ font-size:.82rem; font-weight:700; letter-spacing:.6px; text-transform:uppercase;
  color:var(--muted); margin-bottom:0; }
.panel-title{ font-family:'Space Grotesk'; font-size:1.7rem; font-weight:700; margin:0 0 8px; }
.note{ color:var(--muted); font-size:.92rem; line-height:1.45; margin:6px 0; }

.chip{ display:inline-block; padding:4px 12px; border-radius:999px;
  font-size:.86rem; font-weight:700; white-space:nowrap; }

.pred-card{
  position:relative; border-radius:16px; padding:18px 20px; margin:2px 0 12px;
  background:
     radial-gradient(140% 120% at 0% 0%, color-mix(in srgb, var(--c) 22%, transparent), transparent 60%),
     rgba(255,255,255,.04);
  border:1px solid color-mix(in srgb, var(--c) 45%, var(--glass-brd));
  box-shadow:0 10px 28px rgba(0,0,0,.45), inset 0 0 40px color-mix(in srgb,var(--c) 8%,transparent);
}
.pred-card .lbl{ font-size:.82rem; letter-spacing:.6px; text-transform:uppercase; color:var(--muted); }
.pred-card .name{ font-family:'Space Grotesk'; font-size:2.7rem; font-weight:800; color:var(--c); line-height:1.05; margin:4px 0 12px; }
.badge{ display:inline-block; padding:5px 13px; border-radius:999px; font-size:.88rem; font-weight:800; letter-spacing:.4px; }
.meta{ color:var(--muted); font-size:.95rem; margin-top:12px; }
.meta b{ color:var(--txt); font-family:'JetBrains Mono'; }

.srow{ display:flex; align-items:center; gap:12px; padding:12px 15px; margin:6px 0;
  border-radius:12px; background:rgba(255,255,255,.03);
  border:1px solid var(--glass-brd); border-left:4px solid var(--c); }
.srow.win{ background:color-mix(in srgb,var(--c) 12%, rgba(255,255,255,.03)); }
.srow .rank{ width:24px; height:24px; border-radius:50%; display:grid; place-items:center;
  font-size:.8rem; font-weight:800; background:rgba(255,255,255,.08); color:var(--muted); }
.srow .sval{ margin-left:auto; font-family:'JetBrains Mono'; font-weight:700; font-size:1.35rem; color:var(--c); }
.srow .top{ font-size:.7rem; font-weight:800; color:#0a0b14; background:var(--c); padding:2px 8px; border-radius:6px; letter-spacing:.5px; }

.drow{ display:flex; align-items:center; gap:11px; padding:10px 14px; margin:5px 0;
  border-radius:11px; background:rgba(255,255,255,.025);
  border-left:3px solid var(--c); transition:transform .12s ease, background .12s ease; }
.drow:hover{ transform:translateX(3px); background:rgba(255,255,255,.05); }
.drow .dtext{ font-size:1.05rem; color:var(--c); }
.drow .phi{ margin-left:auto; font-family:'JetBrains Mono'; font-weight:700; font-size:1.1rem; color:var(--c); }

.brow{ display:flex; align-items:center; gap:10px; padding:8px 2px; font-size:1.02rem; }
.brow .dot{ width:8px; height:8px; border-radius:50%; background:var(--c); flex:0 0 auto; }
.brow .src{ margin-left:auto; font-size:.72rem; color:var(--muted); font-family:'JetBrains Mono';
  border:1px solid var(--glass-brd); padding:1px 7px; border-radius:6px; }

/* 원리 페이지 (컴팩트) */
.hero.tight{ padding:12px 22px; margin-bottom:8px; }
.hero.tight h1{ font-size:2.1rem; }
.hero.tight .sub{ font-size:.95rem; }
.ptag2{ font-family:'Space Grotesk'; font-size:1.12rem; font-weight:700; color:var(--txt); margin:8px 0 2px; }
.legend{ display:flex; flex-wrap:wrap; gap:4px 16px; font-size:.84rem; color:var(--muted); margin:4px 2px 6px; }
.legend span{ font-weight:600; }
.stepn{ display:flex; gap:10px; align-items:flex-start; margin:6px 0; font-size:.95rem; }
.stepn .num{ flex:0 0 auto; width:24px; height:24px; border-radius:7px; display:grid; place-items:center;
  font-weight:800; font-size:.8rem;
  background:color-mix(in srgb,var(--c) 18%,transparent); color:var(--c);
  border:1px solid color-mix(in srgb,var(--c) 45%,transparent); }
.stepn .tx{ color:var(--muted); line-height:1.35; }
.stepn .tx b{ color:var(--txt); }

.empty{ text-align:center; padding:48px 20px; border-radius:18px; margin-top:6px;
  background:var(--glass); border:1px dashed var(--glass-brd); }
.empty .big{ font-size:3.4rem; }
.empty .t{ font-family:'Space Grotesk'; font-size:1.6rem; font-weight:700; margin-top:8px; }
.empty .s{ color:var(--muted); margin-top:6px; font-size:1.02rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="모델 로딩 중... (최초 1회)")
def load_pipeline():
    return FashionCBD()


pipe = load_pipeline()


# 클래스 색: 비건=에메랄드, 비(非)비건=앰버. (ethics.vegan 기준 — 일반적 N-클래스에도 동작)
def palette(cid: str) -> dict:
    if pipe.descriptors[cid]["ethics"]["vegan"]:
        return {"strong": "#34d399", "light": "#6ee7b7"}
    return {"strong": "#f59e0b", "light": "#fcd34d"}


def chip_html(cid: str) -> str:
    p = palette(cid)
    name = html.escape(pipe.descriptors[cid]["name_ko"])
    return (f'<span class="chip" style="background:{p["strong"]}22;'
            f'color:{p["strong"]};border:1px solid {p["strong"]}55">{name}</span>')


# 전체 프로세스 다이어그램 (DOT — graphviz 가 프론트에서 SVG 렌더)
PROCESS_DOT = r"""
digraph G {
  rankdir=LR; bgcolor="transparent"; compound=true; nodesep=0.22; ranksep=0.45;
  node [shape=box, style="rounded,filled", fontname="Inter", fontsize=11,
        fontcolor="#e8eaf2", color="#2a2f48", fillcolor="#161a2c", penwidth=1.2, margin="0.16,0.09"];
  edge [color="#8a90a8", penwidth=1.5, arrowsize=0.8];

  subgraph cluster_off {
    label="준비 (오프라인 · 1회성)"; fontname="Space Grotesk"; fontcolor="#9aa0b4";
    color="#2a2f48"; style="rounded"; margin=14;
    A [label="① 클래스·윤리 정의"];
    B [label="② LLM 묘사문 생성"];
    C [label="③ 전문가 검수 (HITL)"];
    D [label="④ 묘사문 임베딩\n(텍스트 인코더)"];
    E [label="묘사문 뱅크 (.pt)", shape=cylinder, fillcolor="#13251c", color="#34d399", fontcolor="#a7f3d0"];
    A -> B -> C -> D -> E;
  }

  M [label="Marqo FashionSigLIP\n이미지·텍스트 공용 인코더",
     fillcolor="#241a4d", color="#8b5cf6", penwidth=2.2, fontcolor="#e9e3ff"];

  subgraph cluster_on {
    label="추론 (온라인 · 매 요청)"; fontname="Space Grotesk"; fontcolor="#9aa0b4";
    color="#2a2f48"; style="rounded"; margin=14;
    F [label="입력 이미지 (+ROI)"];
    G [label="이미지 임베딩\n(이미지 인코더)"];
    H [label="코사인 유사도 φ\n(이미지 ↔ 각 묘사문)"];
    I [label="클래스별 평균  s(c,x)"];
    J [label="argmax → 예측 + 근거"];
    K [label="윤리 매핑 (비건·등급)", fillcolor="#33240f", color="#f59e0b", fontcolor="#fcd34d"];
    F -> G -> H -> I -> J -> K;
  }

  M -> D [style=dashed, color="#8b5cf6", fontcolor="#b9a8ff", fontsize=10, label="텍스트 인코딩"];
  M -> G [style=dashed, color="#8b5cf6", fontcolor="#b9a8ff", fontsize=10, label="이미지 인코딩"];
  E -> H [color="#34d399", fontcolor="#7fe6bb", fontsize=10, label="묘사문 벡터 재사용"];
}
"""


# ════════════════════════════ 페이지 ①: 판별 ════════════════════════════
def page_classify():
    classes_str = " · ".join(c["name_ko"] for c in pipe.descriptors.values())
    st.markdown(
        '<div class="hero">'
        '<h1>설명 가능한 패션 소재 분류</h1>'
        '<div class="sub">판단의 <b>근거</b>까지 보여주는 묘사문 기반 제로샷 분류</div>'
        f'<div><span class="pill">🧠 CBD · ICLR 2023</span>'
        f'<span class="pill">⚙️ {html.escape(pipe.bb.name)} · {pipe.bb.device}</span>'
        f'<span class="pill">🏷️ {html.escape(classes_str)}</span></div>'
        '</div>', unsafe_allow_html=True)

    with st.sidebar:
        st.markdown('<div class="panel-title">⬆️ 입력</div>', unsafe_allow_html=True)
        up = st.file_uploader("이미지 업로드", type=["jpg", "jpeg", "png", "webp"])
        use_roi = st.checkbox("관심영역(ROI) 지정", value=False, help="끄면 전체 이미지를 분석합니다")
        bbox = None
        if up:
            img = Image.open(up).convert("RGB")
            W, H = img.size
            if use_roi:
                st.caption(f"이미지 크기: {W}×{H}")
                x = st.slider("x", 0, W - 1, 0)
                y = st.slider("y", 0, H - 1, 0)
                w = st.slider("w", 1, W - x, W - x)
                h = st.slider("h", 1, H - y, H - y)
                bbox = [x, y, w, h]

    if not up:
        st.markdown(
            '<div class="empty"><div class="big">🧵</div>'
            '<div class="t">이미지를 업로드하세요</div>'
            '<div class="s">왼쪽 사이드바에서 소재가 보이는 근접 사진을 올리면 분석이 시작됩니다.</div>'
            '</div>', unsafe_allow_html=True)
        return

    # 동물부속 탐지는 UI 에서 숨겼고 아직 임계값 미튜닝(match_pct 포화로 오탐) → 윤리 배지를
    # 뒤집지 않도록 비활성화. threshold>100 이면 match_pct 가 절대 못 넘어 flags=[] →
    # vegan 여부는 예측 클래스의 tier 기준으로만 결정된다 (비건 가죽=tier V=vegan).
    pipe.cfg["inference"]["animal_part_threshold"] = 101.0
    result = pipe.infer(img, bbox=bbox, image_id=up.name)
    pred, ethics = result["prediction"], result["ethics"]

    col1, col2, col3 = st.columns([1, 1, 1], gap="small")

    # 1열: 입력 이미지
    with col1:
        st.markdown('<div class="panel-tag">Step 1 · Input</div>'
                    '<div class="panel-title">입력 이미지</div>', unsafe_allow_html=True)
        shown = img.copy()
        if bbox:
            d = ImageDraw.Draw(shown)
            x, y, w, h = bbox
            d.rectangle([x, y, x + w, y + h], outline=(52, 211, 153), width=max(3, W // 200))
        st.image(shown, width="stretch")
        st.markdown(f'<div class="note">🔎 질의 · “{html.escape(result["input"]["query"])}”</div>',
                    unsafe_allow_html=True)

    # 2열: 묘사문 뱅크
    with col2:
        st.markdown('<div class="panel-tag">Step 2 · Pipeline</div>'
                    '<div class="panel-title">묘사문 뱅크</div>', unsafe_allow_html=True)
        for cid, c in pipe.descriptors.items():
            p = palette(cid)
            with st.expander(f"{c['name_ko']}  ·  {len(c['descriptors'])}개", expanded=True):
                rows = "".join(
                    f'<div class="brow" style="--c:{p["strong"]}">'
                    f'<span class="dot"></span>'
                    f'<span style="color:{p["light"]}">{html.escape(d["text_ko"])}</span>'
                    f'<span class="src">{html.escape(d["source"])}</span></div>'
                    for d in c["descriptors"])
                st.markdown(rows, unsafe_allow_html=True)
        st.markdown('<div class="note">이미지 ↔ 묘사문 코사인 유사도 φ → 클래스별 <b>평균</b> → argmax</div>',
                    unsafe_allow_html=True)

    # 3열: 판정 결과
    with col3:
        st.markdown('<div class="panel-tag">Step 3 · Result</div>'
                    '<div class="panel-title">판정 결과</div>', unsafe_allow_html=True)

        p = palette(pred["class_id"])
        vegan = ethics["vegan"]
        badge_bg = "#34d399" if vegan else "#fb7185"
        badge_txt = "VEGAN" if vegan else "NON-VEGAN"
        st.markdown(
            f'<div class="pred-card" style="--c:{p["strong"]}">'
            f'<div class="lbl">최종 예측</div>'
            f'<div class="name">{html.escape(pred["name_ko"])}</div>'
            f'<span class="badge" style="background:{badge_bg}22;color:{badge_bg};border:1px solid {badge_bg}66">'
            f'{"✅" if vegan else "🚫"} {badge_txt}</span>'
            f'<span class="badge" style="margin-left:8px;background:rgba(255,255,255,.06);'
            f'color:#cdd2e4;border:1px solid var(--glass-brd)">등급 {html.escape(ethics["tier"])}</span>'
            f'<div class="meta">s(c,x) = <b>{pred["score"]:.4f}</b> · {html.escape(" / ".join(ethics["reasons"]))}</div>'
            f'</div>', unsafe_allow_html=True)

        st.markdown('<div class="panel-tag">클래스 점수 · s(c,x) = φ 평균</div>', unsafe_allow_html=True)
        srows = ""
        for i, r in enumerate(result["ranking"]):
            ps = palette(r["class"])
            win = " win" if i == 0 else ""
            top = '<span class="top">TOP</span>' if i == 0 else ""
            srows += (f'<div class="srow{win}" style="--c:{ps["strong"]}">'
                      f'<span class="rank">{i + 1}</span>{chip_html(r["class"])}'
                      f'{top}<span class="sval">{r["score"]:.4f}</span></div>')
        st.markdown(srows, unsafe_allow_html=True)

        st.markdown('<div class="panel-tag" style="margin-top:14px">묘사문별 유사도 φ · 내림차순</div>',
                    unsafe_allow_html=True)
        drows = ""
        for d in result["descriptor_scores"]:
            pd = palette(d["class"])
            drows += (f'<div class="drow" style="--c:{pd["light"]}">{chip_html(d["class"])}'
                      f'<span class="dtext">{html.escape(d["text_ko"])}</span>'
                      f'<span class="phi">{d["phi"]:.4f}</span></div>')
        st.markdown(f'<div class="dlist">{drows}</div>', unsafe_allow_html=True)

        with st.expander("결과 JSON (출력 계약 §10)"):
            st.json(result)


# ════════════════════════════ 페이지 ②: 원리 ════════════════════════════
def page_principle():
    st.markdown(
        '<div class="hero tight">'
        '<h1>원리 — 어떻게 판단하나</h1>'
        '<div class="sub">클래스 이름이 아니라 <b>눈에 보이는 특징(묘사문)</b>과 비교해 '
        '판단의 <b>근거</b>를 남긴다 · CBD (ICLR 2023)</div>'
        '</div>', unsafe_allow_html=True)

    st.markdown('<div class="ptag2">전체 프로세스 · 모델 사용부터 판정까지</div>', unsafe_allow_html=True)
    st.graphviz_chart(PROCESS_DOT)
    st.markdown(
        '<div class="legend">'
        '<span style="color:#b9a8ff">● 백본 모델 (이미지·텍스트 → 같은 공간 벡터)</span>'
        '<span style="color:#a7f3d0">● 묘사문 뱅크</span>'
        '<span style="color:#fcd34d">● 윤리 매핑</span></div>', unsafe_allow_html=True)

    c1, c2 = st.columns(2, gap="small")
    with c1:
        st.markdown('<div class="ptag2" style="color:#b9a8ff">준비 · 오프라인 (1회성)</div>',
                    unsafe_allow_html=True)
        steps_off = [
            ("①", "<b>클래스·윤리 정의</b> — 구분 대상 + 윤리 등급"),
            ("②", "<b>LLM 묘사문 생성</b> — 클래스별 시각 특징 문장 초안"),
            ("③", "<b>전문가 검수(HITL)</b> — 비시각·중의·중복 제거"),
            ("④", "<b>묘사문 임베딩</b> — 텍스트 인코더 → 뱅크(.pt)"),
        ]
        st.markdown("".join(
            f'<div class="stepn" style="--c:#8b5cf6"><span class="num">{n}</span>'
            f'<span class="tx">{t}</span></div>' for n, t in steps_off), unsafe_allow_html=True)
    with c2:
        st.markdown('<div class="ptag2" style="color:#7fe6ff">추론 · 온라인 (매 요청)</div>',
                    unsafe_allow_html=True)
        steps_on = [
            ("1", "<b>이미지 임베딩</b> — 같은 모델의 이미지 인코더"),
            ("2", "<b>유사도 φ</b> — 이미지 ↔ 각 묘사문 코사인 유사도"),
            ("3", "<b>평균 s(c,x)</b> — 클래스 묘사문들의 φ 평균"),
            ("4", "<b>argmax + 근거</b> — 최고 점수 클래스 + 높은 φ 묘사문"),
            ("5", "<b>윤리 매핑</b> — 클래스 → 비건 여부·등급"),
        ]
        st.markdown("".join(
            f'<div class="stepn" style="--c:#22d3ee"><span class="num">{n}</span>'
            f'<span class="tx">{t}</span></div>' for n, t in steps_on), unsafe_allow_html=True)

    st.latex(r"s(c,x)=\frac{1}{|D(c)|}\sum_{d\in D(c)}\varphi(d,x)\qquad \hat{c}=\arg\max_{c}\, s(c,x)")
    st.markdown(
        '<div class="note" style="margin-top:-8px">φ = 코사인 유사도 · '
        's(c,x) = 클래스 묘사문 φ <b>평균</b> · 가장 큰 클래스가 예측. '
        '특징 문장을 거치므로 <b>어떤 특징이 높은 점수를 받았는지가 곧 근거</b>가 된다.</div>',
        unsafe_allow_html=True)


# ════════════════════════════ 내비게이션 ════════════════════════════
nav = st.navigation([
    st.Page(page_classify, title="판별", icon=":material/search:", default=True),
    st.Page(page_principle, title="원리", icon=":material/account_tree:"),
])
nav.run()
