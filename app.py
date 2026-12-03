import html
import json
from datetime import datetime
from pathlib import Path

import pandas as pd
import streamlit as st

from rag import projects
from rag.qa import AVAILABLE_MODELS, LLM_MODEL
from rag.run_traced import run_traced

BASE_DIR = Path(__file__).resolve().parent
EVENTS_FILE = BASE_DIR / "logs" / "rag_events.jsonl"
INDEX_STATUS = BASE_DIR / "logs" / "index_status.json"
BENCHMARK = "__benchmark__"
BENCHMARK_NAME = "realworld-flask"

PAGES = ["Ask", "Explorer", "Projects", "Benchmark", "Observability"]
PAGE_ICONS = {"Ask": "💬", "Explorer": "🗂️", "Projects": "📦", "Benchmark": "📊", "Observability": "📈"}

st.set_page_config(page_title="RepoDoc AI", page_icon="📚", layout="wide",
                   initial_sidebar_state="expanded")

# --------------------------------------------------------------------------- styles
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap');

    :root {
        color-scheme: light;
        --bg: #f4f5fa;
        --surface: #ffffff;
        --ink: #111827;
        --muted: #5b6478;
        --line: #e3e6ef;
        --brand: #4f46e5;
        --brand-2: #7c3aed;
        --brand-soft: #eef0ff;
        --ok: #0f8a5f;
        --ok-soft: #e3f7ee;
        --warn: #a15c00;
        --warn-soft: #fff4df;
        --side: #0d1221;
        --side-2: #151b2e;
        --side-ink: #c7cee0;
    }

    html, body, .stApp, [class*="css"], .stMarkdown, button, input, textarea {
        font-family: 'Inter', system-ui, -apple-system, Segoe UI, sans-serif !important;
    }
    code, pre, .stCode * { font-family: 'JetBrains Mono', ui-monospace, monospace !important; }

    .stApp, [data-testid="stMain"], [data-testid="stHeader"] { background: var(--bg) !important; }
    [data-testid="stMainBlockContainer"], .block-container {
        padding-top: 3.2rem !important; max-width: 1280px;
    }
    #MainMenu, footer, [data-testid="stToolbar"] { visibility: hidden; }

    .stMarkdown, .stMarkdown p, .stMarkdown li { color: var(--ink); }
    h1, h2, h3, h4 { color: var(--ink) !important; letter-spacing: -0.02em; }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }

    /* ---------- sidebar ---------- */
    [data-testid="stSidebar"], [data-testid="stSidebar"] > div:first-child {
        background: linear-gradient(180deg, var(--side) 0%, #10162a 100%) !important;
        border-right: none !important;
    }
    [data-testid="stSidebar"] * { color: var(--side-ink); }
    [data-testid="stSidebar"] hr { border-color: #232b44 !important; }
    .brand { display:flex; align-items:center; gap:.6rem; margin:.2rem 0 1.4rem; }
    .brand-logo {
        width: 38px; height: 38px; border-radius: 11px; display:grid; place-items:center;
        background: linear-gradient(135deg, #6366f1, #a855f7); font-size: 1.15rem;
        box-shadow: 0 6px 18px rgba(124, 58, 237, .45);
    }
    .brand-name { color:#fff !important; font-weight:800; font-size:1.2rem; letter-spacing:-.02em; line-height:1.1; }
    .brand-tag { color:#8891ab !important; font-size:.75rem; }
    .side-label {
        color:#7d87a3 !important; font-size:.68rem; font-weight:700; letter-spacing:.12em;
        text-transform:uppercase; margin:1.1rem 0 .4rem;
    }

    /* nav radio -> menu */
    [data-testid="stSidebar"] [role="radiogroup"] { gap: 2px; }
    [data-testid="stSidebar"] [role="radiogroup"] label {
        width: 100%; padding: .55rem .75rem; border-radius: 10px; margin: 0;
        transition: background .15s;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label > div:first-child { display: none; }
    [data-testid="stSidebar"] label[data-testid="stRadioOption"] > div > div:not([data-testid="stMarkdownContainer"]) { display: none !important; }
    [data-testid="stSidebar"] label[data-testid="stRadioOption"] > div { display: block !important; }
    [data-testid="stSidebar"] [role="radiogroup"] label p { font-weight: 600; font-size: .93rem; color: var(--side-ink) !important; }
    [data-testid="stSidebar"] [role="radiogroup"] label:hover { background: var(--side-2); }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
        background: linear-gradient(90deg, rgba(99,102,241,.28), rgba(124,58,237,.12));
        box-shadow: inset 3px 0 0 #818cf8;
    }
    [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) p { color: #fff !important; }

    [data-testid="stSidebar"] [data-testid="stSelectbox"] [role="group"],
    [data-testid="stSidebar"] [data-baseweb="select"] > div {
        background: var(--side-2) !important; border: 1px solid #2a3350 !important; border-radius: 10px !important;
    }
    [data-testid="stSidebar"] [data-baseweb="select"] *,
    [data-testid="stSidebar"] [data-testid="stSelectbox"] input,
    [data-testid="stSidebar"] [data-testid="stSelectbox"] svg {
        color: #e7eaf3 !important; -webkit-text-fill-color: #e7eaf3 !important; fill: #c7cee0 !important;
        background: transparent !important;
    }

    .status-box {
        background: var(--side-2); border: 1px solid #232b44; border-radius: 12px;
        padding: .8rem .9rem; font-size: .82rem; margin-top: .6rem;
    }
    .status-row { display:flex; justify-content:space-between; padding:.22rem 0; }
    .status-row span:first-child { color:#7d87a3 !important; }
    .status-row span:last-child { color:#e7eaf3 !important; font-weight:600; text-align:right; }
    .dot { display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:6px; }
    .dot.on { background:#34d399; box-shadow:0 0 0 3px rgba(52,211,153,.18); }
    .dot.off { background:#f87171; box-shadow:0 0 0 3px rgba(248,113,113,.18); }
    .side-foot { color:#5d6681 !important; font-size:.72rem; text-align:center; margin-top:1.6rem; }

    /* ---------- hero ---------- */
    .hero {
        position: relative; overflow: hidden; border-radius: 20px; padding: 1.7rem 1.9rem;
        background: radial-gradient(1200px 300px at 100% 0%, rgba(168,85,247,.55), transparent 60%),
                    linear-gradient(120deg, #312e81 0%, #4f46e5 55%, #6d28d9 100%);
        box-shadow: 0 18px 40px -18px rgba(79,70,229,.55); margin-bottom: 1.2rem;
    }
    .hero * { color: #fff !important; }
    .hero-eyebrow { font-size:.72rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; opacity:.8; }
    .hero-title { font-size: 2rem; font-weight: 800; letter-spacing: -.03em; margin: .35rem 0 .3rem; line-height:1.15; }
    .hero-title .hl { background: rgba(255,255,255,.16); padding: 0 .45rem; border-radius: 8px; }
    .hero-sub { opacity: .85; font-size: .98rem; max-width: 760px; }
    .hero-chips { display:flex; flex-wrap:wrap; gap:.5rem; margin-top:1.1rem; }
    .hero-chip {
        background: rgba(255,255,255,.14); border: 1px solid rgba(255,255,255,.22);
        border-radius: 999px; padding: .32rem .8rem; font-size: .8rem; font-weight: 600;
        backdrop-filter: blur(4px);
    }
    .page-head { margin-bottom: 1.2rem; }
    .page-head .eyebrow { color: var(--brand) !important; font-size:.72rem; font-weight:700; letter-spacing:.14em; text-transform:uppercase; }
    .page-head .title { color: var(--ink) !important; font-size: 1.85rem; font-weight: 800; letter-spacing:-.03em; margin:.2rem 0; }
    .page-head .sub { color: var(--muted) !important; }

    /* ---------- cards (containers with key starting card) ---------- */
    [class*="st-key-card"] {
        background: var(--surface) !important; border: 1px solid var(--line) !important;
        border-radius: 16px !important; padding: 1.1rem 1.2rem !important;
        box-shadow: 0 1px 2px rgba(16,24,40,.04), 0 8px 24px -16px rgba(16,24,40,.12);
    }
    .card-title { font-weight: 700; font-size: 1.02rem; color: var(--ink) !important; margin-bottom: .2rem; }
    .card-sub { color: var(--muted) !important; font-size: .85rem; margin-bottom: .6rem; }

    .kpi {
        background: var(--surface); border: 1px solid var(--line); border-radius: 14px;
        padding: .95rem 1rem; height: 100%;
        box-shadow: 0 1px 2px rgba(16,24,40,.04);
    }
    .kpi-label { color: var(--muted) !important; font-size: .78rem; font-weight: 600; }
    .kpi-value { color: var(--ink) !important; font-size: 1.6rem; font-weight: 800; letter-spacing: -.02em; margin-top:.15rem; }
    .kpi-note { color: #8a92a6 !important; font-size: .74rem; margin-top: .1rem; }

    /* ---------- inputs & buttons ---------- */
    .stTextArea textarea, .stTextInput input {
        background: #fff !important; color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important;
        border: 1px solid #d5d9e5 !important; border-radius: 12px !important; font-size: 1rem !important;
    }
    .stTextArea textarea:focus, .stTextInput input:focus {
        border-color: var(--brand) !important; box-shadow: 0 0 0 3px rgba(79,70,229,.14) !important;
    }
    [data-testid="stForm"] { border: none !important; padding: 0 !important; }
    [data-testid="stWidgetLabel"] p { color: var(--ink) !important; font-weight: 600; }

    div.stButton > button, [data-testid="stFormSubmitButton"] button {
        background: linear-gradient(135deg, #4f46e5, #6d28d9) !important; color: #fff !important;
        border: none !important; border-radius: 11px !important; font-weight: 600 !important;
        min-height: 44px; box-shadow: 0 6px 16px -8px rgba(79,70,229,.8);
    }
    div.stButton > button p, [data-testid="stFormSubmitButton"] button p { color: #fff !important; }
    div.stButton > button:hover, [data-testid="stFormSubmitButton"] button:hover { filter: brightness(1.08); }

    div[class*="st-key-chip"] div.stButton > button {
        background: #fff !important; border: 1px solid var(--line) !important; box-shadow: none !important;
        min-height: 40px; text-align: left; justify-content: flex-start;
    }
    div[class*="st-key-chip"] div.stButton > button p { color: #343b4f !important; font-weight: 500 !important; }
    div[class*="st-key-chip"] div.stButton > button:hover { border-color: #a5b4fc !important; background: var(--brand-soft) !important; }
    div[class*="st-key-danger"] div.stButton > button { background: #fff !important; border: 1px solid #f3c2c2 !important; box-shadow:none !important; }
    div[class*="st-key-danger"] div.stButton > button p { color: #b42318 !important; }

    [data-baseweb="select"] > div { border-radius: 10px !important; }

    /* ---------- answer ---------- */
    .answer-head { display:flex; justify-content:space-between; align-items:center; margin-bottom:.4rem; }
    .answer-title { font-weight: 800; font-size: 1.15rem; color: var(--ink) !important; }
    .pill { display:inline-flex; align-items:center; gap:.35rem; padding:.28rem .7rem; border-radius:999px; font-size:.75rem; font-weight:700; }
    .pill.ok { background: var(--ok-soft); color: var(--ok) !important; }
    .pill.warn { background: var(--warn-soft); color: var(--warn) !important; }
    .question-echo { color: var(--muted) !important; font-size: .9rem; margin-bottom: .7rem; }
    .src-chips { display:flex; flex-wrap:wrap; gap:.4rem; margin-top:.8rem; }
    .src-chip {
        font-family: 'JetBrains Mono', monospace; font-size: .78rem; padding: .25rem .6rem;
        background: var(--brand-soft); color: #3730a3 !important; border-radius: 8px; border: 1px solid #dfe3ff;
    }
    .abstain {
        background: linear-gradient(180deg, #fffaf0, #fff6e6); border: 1px solid #f3d9a4;
        border-radius: 12px; padding: 1rem 1.1rem;
    }
    .abstain b { color: #7a4b00 !important; }
    .abstain p { color: #5e4a1c !important; margin: .35rem 0 0; font-size: .92rem; }

    .pipeline { display:flex; align-items:stretch; gap:.5rem; margin: 1rem 0 0; flex-wrap: wrap; }
    .step {
        flex:1; min-width: 150px; background: #fafbff; border:1px solid var(--line); border-radius: 12px;
        padding: .6rem .8rem; display:flex; gap:.6rem; align-items:center;
    }
    .step-n {
        width: 26px; height: 26px; border-radius: 8px; display:grid; place-items:center; font-weight:800;
        background: var(--brand-soft); color: var(--brand) !important; font-size:.8rem; flex-shrink:0;
    }
    .step b { color: var(--ink) !important; font-size: .85rem; display:block; }
    .step span { color: var(--muted) !important; font-size: .76rem; }
    .arrow { align-self:center; color:#b4bbcc !important; font-weight:700; }

    .ev-row { display:flex; justify-content:space-between; align-items:center; padding:.45rem 0; border-bottom:1px dashed var(--line); }
    .ev-row:last-child { border-bottom:none; }
    .ev-rank { width:22px; height:22px; border-radius:6px; background:#f1f2f7; display:grid; place-items:center; font-size:.72rem; font-weight:700; color:#5b6478 !important; margin-right:.55rem; flex-shrink:0; }
    .ev-file { font-family:'JetBrains Mono', monospace; font-size:.78rem; color: var(--ink) !important; word-break: break-all; }
    .ev-meta { color:#8a92a6 !important; font-size:.72rem; white-space:nowrap; margin-left:.5rem; }
    .bar { height:5px; border-radius:999px; background:#eef0f6; margin-top:.3rem; overflow:hidden; }
    .bar > div { height:100%; background: linear-gradient(90deg,#6366f1,#a855f7); }

    .empty {
        text-align:center; padding: 2.2rem 1rem; color: var(--muted) !important;
        border: 1.5px dashed #d5d9e5; border-radius: 16px; background: #fbfbfe;
    }
    .empty b { color: var(--ink) !important; display:block; font-size:1.05rem; margin-bottom:.3rem; }

    [data-testid="stExpander"] { background:#fff !important; border:1px solid var(--line) !important; border-radius:12px !important; }
    [data-testid="stExpander"] summary p { color: var(--ink) !important; font-weight: 600; }
    .stTabs [data-baseweb="tab-list"] { gap: .3rem; }
    .stTabs [data-baseweb="tab"] p { font-weight: 600; }
    .stMarkdown code { color:#3730a3 !important; background:#eef0ff !important; border-radius:5px; padding:1px 5px; }
    [data-testid="stAlert"] p { color: var(--ink) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------------------------------- helpers
def esc(value):
    return html.escape(str(value))


def read_json(path):
    try:
        with open(path, "r", encoding="utf-8") as file:
            return json.load(file)
    except (OSError, json.JSONDecodeError):
        return {}


def read_events():
    events = []
    try:
        with open(EVENTS_FILE, "r", encoding="utf-8") as file:
            for line in file:
                try:
                    events.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        pass
    return events


def kpi(label, value, note=""):
    st.markdown(
        f'<div class="kpi"><div class="kpi-label">{esc(label)}</div>'
        f'<div class="kpi-value">{esc(value)}</div><div class="kpi-note">{esc(note)}</div></div>',
        unsafe_allow_html=True,
    )


def page_head(eyebrow, title, sub):
    st.markdown(
        f'<div class="page-head"><div class="eyebrow">{esc(eyebrow)}</div>'
        f'<div class="title">{esc(title)}</div><div class="sub">{esc(sub)}</div></div>',
        unsafe_allow_html=True,
    )


def card_title(title, sub=""):
    st.markdown(
        f'<div class="card-title">{esc(title)}</div>' + (f'<div class="card-sub">{esc(sub)}</div>' if sub else ""),
        unsafe_allow_html=True,
    )


def is_refusal(answer):
    return str(answer or "").strip().strip(".").upper() == "INSUFFICIENT EVIDENCE"


def is_unclear(answer):
    """An answer with no real content, e.g. only "[1]" or a lone file name."""
    import re
    return len(re.findall(r"[A-Za-z]{2,}", str(answer or ""))) < 3


def unique_sources(chunks):
    return list(dict.fromkeys(c.get("source", "unknown") for c in chunks if isinstance(c, dict)))


def main_collection():
    try:
        from rag.retrieve import _current_collection
        return _current_collection()
    except ImportError:
        from rag.retrieve import collection
        return collection


@st.cache_data(ttl=30, show_spinner=False)
def load_index(project_key):
    """All chunks of a project as a DataFrame (source, chunk_index, language, words, text)."""
    try:
        coll = main_collection() if project_key == BENCHMARK else projects.collection(project_key)
        data = coll.get(include=["metadatas", "documents"])
    except Exception:
        return None
    rows = []
    for doc, meta in zip(data.get("documents") or [], data.get("metadatas") or []):
        if doc is None or meta is None:
            continue
        source = meta.get("source", "unknown")
        rows.append({
            "source": source,
            "chunk_index": meta.get("chunk_index", 0),
            "language": meta.get("language") or projects.language_of(source) or "other",
            "words": len(doc.split()),
            "text": doc,
        })
    return pd.DataFrame(rows, columns=["source", "chunk_index", "language", "words", "text"])


@st.cache_data(ttl=15, show_spinner=False)
def ollama_online():
    try:
        import ollama
        ollama.list()
        return True
    except Exception:
        return False


def project_name(key):
    if key == BENCHMARK:
        return BENCHMARK_NAME
    entry = projects.get_project(key)
    return entry["name"] if entry else "Unknown project"


def full_file_path(project_key, source):
    candidates = (
        [BASE_DIR / source, BASE_DIR / "corpus" / source]
        if project_key == BENCHMARK else [projects.project_files_dir(project_key) / source]
    )
    for path in candidates:
        try:
            if path.is_file():
                return path
        except OSError:
            continue
    return None


# --------------------------------------------------------------------------- state
for pending, target in (("pending_project", "project_choice"), ("pending_page", "nav")):
    if pending in st.session_state:
        st.session_state[target] = st.session_state.pop(pending)

project_keys = [BENCHMARK] + [p["id"] for p in projects.list_projects()]
if st.session_state.get("project_choice") not in project_keys:
    st.session_state["project_choice"] = BENCHMARK


# --------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.markdown(
        '<div class="brand"><div class="brand-logo">📚</div><div>'
        '<div class="brand-name">RepoDoc AI</div><div class="brand-tag">Local repository Q&amp;A</div>'
        '</div></div>',
        unsafe_allow_html=True,
    )
    page = st.radio("Navigation", PAGES, key="nav", label_visibility="collapsed",
                    format_func=lambda p: f"{PAGE_ICONS[p]}   {p}")

    st.markdown('<div class="side-label">Project</div>', unsafe_allow_html=True)
    project = st.selectbox(
        "Project", project_keys, key="project_choice", label_visibility="collapsed",
        format_func=lambda k: f"⭐ {BENCHMARK_NAME} (benchmark)" if k == BENCHMARK else f"📦 {project_name(k)}",
    )
    st.markdown('<div class="side-label">Language model</div>', unsafe_allow_html=True)
    selected_model = st.selectbox(
        "Model", AVAILABLE_MODELS, label_visibility="collapsed",
        index=AVAILABLE_MODELS.index(LLM_MODEL) if LLM_MODEL in AVAILABLE_MODELS else 0,
    )

    index_df = load_index(project)
    files_n = index_df["source"].nunique() if index_df is not None else None
    chunks_n = len(index_df) if index_df is not None else None
    online = ollama_online()
    st.markdown(
        f"""
        <div class="status-box">
            <div class="status-row"><span>Ollama</span><span><i class="dot {'on' if online else 'off'}"></i>{'online' if online else 'offline'}</span></div>
            <div class="status-row"><span>Files</span><span>{files_n if files_n is not None else '—'}</span></div>
            <div class="status-row"><span>Chunks</span><span>{chunks_n if chunks_n is not None else '—'}</span></div>
            <div class="status-row"><span>Embeddings</span><span>nomic-embed-text</span></div>
            <div class="status-row"><span>Vector store</span><span>ChromaDB</span></div>
        </div>
        <div class="side-foot">BMU · CSE · Academic prototype<br>Runs fully on this machine</div>
        """,
        unsafe_allow_html=True,
    )


# =========================================================================== ASK
if page == "Ask":
    name = project_name(project)
    chips = [f"📁 {files_n if files_n is not None else '—'} files",
             f"🧩 {chunks_n if chunks_n is not None else '—'} chunks",
             f"🤖 {selected_model}", "🔒 100% local"]
    st.markdown(
        f"""
        <div class="hero">
            <div class="hero-eyebrow">Repository assistant</div>
            <div class="hero-title">Ask anything about <span class="hl">{esc(name)}</span></div>
            <div class="hero-sub">Answers are built only from code retrieved from the repository,
            and RepoDoc says so when the code does not contain the answer.</div>
            <div class="hero-chips">{''.join(f'<span class="hero-chip">{esc(c)}</span>' for c in chips)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if not online:
        st.warning("Ollama is not reachable, so questions will fail. Start it with `ollama serve`.")

    if project == BENCHMARK:
        suggestions = [
            "How is JWT authentication implemented?",
            "What algorithm is used to sign JWT tokens?",
            "How are user profiles tested?",
            "Does the application use Redis for caching?",
        ]
        hint = "The last example cannot be answered from this repository; RepoDoc should decline it."
    else:
        suggestions = [
            "What does this project do?",
            "How is the project structured?",
            "How are errors handled?",
            "How do I run the tests?",
        ]
        hint = "Starter questions; ask about specific functions or files for the best results."

    def use_suggestion(text):
        st.session_state["q_input"] = text
        st.session_state["auto_ask"] = True

    with st.container(key="card_ask"):
        with st.form("ask_form", border=False):
            st.text_area("Your question", key="q_input", height=96, max_chars=1000,
                         placeholder="e.g. Where are API errors turned into JSON responses?")
            left, right = st.columns([4, 1])
            with left:
                st.caption("Retrieves the 5 most relevant chunks, then asks the model to answer only from them.")
            with right:
                submitted = st.form_submit_button("Ask RepoDoc  ➜", width="stretch")
        st.markdown('<div class="card-sub" style="margin:.6rem 0 .3rem">Try asking</div>', unsafe_allow_html=True)
        cols = st.columns(2)
        for i, text in enumerate(suggestions):
            with cols[i % 2]:
                st.button(text, key=f"chip_{i}", width="stretch", on_click=use_suggestion, args=(text,))
        st.caption(hint)

    auto = st.session_state.pop("auto_ask", False)
    if submitted or auto:
        question = (st.session_state.get("q_input") or "").strip()
        if not question:
            st.warning("Please type a question first.")
        else:
            with st.spinner(f"Searching {name} and asking {selected_model}…  (CPU-only, this can take a minute or two)"):
                try:
                    if project == BENCHMARK:
                        result = run_traced(question, show_output=False, model=selected_model)
                    else:
                        result = projects.ask(project, question, selected_model)
                    st.session_state["last_result"] = {**result, "project": project, "question": question}
                except Exception as exc:
                    st.error(f"Could not answer that question: {exc}")

    result = st.session_state.get("last_result")
    if result and result.get("project") == project:
        answer = result.get("answer", "INSUFFICIENT EVIDENCE")
        chunks = result.get("chunks", []) or []
        sources = unique_sources(chunks)
        refused = is_refusal(answer)
        unclear = not refused and is_unclear(answer)
        r_sec = result.get("retrieval_seconds", 0) or 0
        g_sec = result.get("generation_seconds", 0) or 0

        st.write("")
        main_col, side_col = st.columns([2.2, 1], gap="medium")
        with main_col:
            with st.container(key="card_answer"):
                pill = ('<span class="pill warn">● Abstained</span>' if refused
                        else '<span class="pill warn">● Unclear answer</span>' if unclear
                        else '<span class="pill ok">● Answer from evidence</span>')
                st.markdown(
                    f'<div class="answer-head"><div class="answer-title">✨ Answer</div>{pill}</div>'
                    f'<div class="question-echo">Q: {esc(result.get("question", ""))}</div>',
                    unsafe_allow_html=True,
                )
                if refused:
                    st.markdown(
                        """
                        <div class="abstain"><b>🛑 Not enough evidence in the repository</b>
                        <p>RepoDoc searched the code, but the retrieved chunks do not support an answer,
                        so it declined instead of guessing. Check the files it searched, or rephrase the
                        question with a specific function, file or setting name.</p></div>
                        """,
                        unsafe_allow_html=True,
                    )
                elif unclear:
                    st.markdown(
                        f"""
                        <div class="abstain"><b>⚠️ The model did not give a usable answer</b>
                        <p>It replied only with <code>{esc(answer.strip()[:80])}</code>. Small models sometimes do
                        this when the retrieved code is only loosely related. Try asking again, rephrase the
                        question, or switch to the other model in the sidebar.</p></div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(answer)
                if sources:
                    st.markdown(
                        f'<div class="card-sub" style="margin:.9rem 0 0">{"Files searched" if refused else "Sources"}</div>'
                        '<div class="src-chips">' + "".join(f'<span class="src-chip">{esc(s)}</span>' for s in sources) + "</div>",
                        unsafe_allow_html=True,
                    )
                st.markdown(
                    f"""
                    <div class="pipeline">
                        <div class="step"><div class="step-n">1</div><div><b>Retrieve</b><span>{len(chunks)} chunks · {r_sec:.2f}s</span></div></div>
                        <div class="arrow">→</div>
                        <div class="step"><div class="step-n">2</div><div><b>Generate</b><span>{esc(result.get('model', selected_model))} · {g_sec:.1f}s</span></div></div>
                        <div class="arrow">→</div>
                        <div class="step"><div class="step-n">3</div><div><b>{'Abstain' if refused else 'Unclear' if unclear else 'Answer'}</b><span>total {r_sec + g_sec:.1f}s</span></div></div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            tab_ev, tab_det = st.tabs(["📄 Retrieved evidence", "🔍 Request details"])
            with tab_ev:
                if not chunks:
                    st.info("No evidence was retrieved.")
                for i, chunk in enumerate(chunks, 1):
                    dist = chunk.get("distance")
                    label = f"{i}. {chunk.get('source', 'unknown')}  ·  chunk {chunk.get('chunk_index', '?')}"
                    if isinstance(dist, (int, float)):
                        label += f"  ·  distance {dist:.3f}"
                    with st.expander(label, expanded=(i == 1)):
                        lang = chunk.get("language") or projects.language_of(chunk.get("source", "")) or "text"
                        st.code(chunk.get("text", ""), language=lang if lang in {"python", "javascript", "typescript", "json", "yaml", "markdown", "sql", "bash", "html", "css", "java", "go"} else "text")
            with tab_det:
                st.markdown(f"**Project:** {esc(project_name(project))}")
                st.markdown(f"**Model:** `{result.get('model', selected_model)}`")
                st.markdown(f"**Trace ID:** `{result.get('trace_id', 'N/A')}`")

        with side_col:
            with st.container(key="card_ranked"):
                card_title("Retrieved chunks", "Ranked by vector distance (lower is closer)")
                dists = [c.get("distance") for c in chunks if isinstance(c.get("distance"), (int, float))]
                lo, hi = (min(dists), max(dists)) if dists else (0, 1)
                rows = ""
                for i, c in enumerate(chunks, 1):
                    d = c.get("distance")
                    width = 100 if not isinstance(d, (int, float)) or hi == lo else 35 + 65 * (hi - d) / (hi - lo)
                    meta = f"{d:.3f}" if isinstance(d, (int, float)) else ""
                    rows += (
                        f'<div class="ev-row"><div style="display:flex;align-items:flex-start;flex:1">'
                        f'<div class="ev-rank">{i}</div><div style="flex:1"><div class="ev-file">{esc(c.get("source", "unknown"))}</div>'
                        f'<div class="bar"><div style="width:{width:.0f}%"></div></div></div></div>'
                        f'<div class="ev-meta">#{esc(c.get("chunk_index", "?"))} · {meta}</div></div>'
                    )
                st.markdown(rows or '<div class="card-sub">Nothing retrieved.</div>', unsafe_allow_html=True)
            st.write("")
            with st.container(key="card_tip"):
                card_title("How RepoDoc answers")
                st.markdown(
                    "1. Your question is embedded with **nomic-embed-text**.\n"
                    "2. ChromaDB returns the 5 closest code chunks.\n"
                    "3. The model answers **only** from those chunks, or replies *INSUFFICIENT EVIDENCE*."
                )
    else:
        st.markdown(
            '<div class="empty"><b>No question yet</b>Type a question above or pick one of the examples.</div>',
            unsafe_allow_html=True,
        )


# =========================================================================== EXPLORER
elif page == "Explorer":
    name = project_name(project)
    page_head("Repository explorer", name, "Everything RepoDoc has indexed for this project, exactly as the retriever sees it.")

    if index_df is None:
        st.error("Could not open the index for this project.")
    elif index_df.empty:
        st.info("This index is empty.")
    else:
        files = (
            index_df.groupby("source")
            .agg(language=("language", "first"), chunks=("chunk_index", "count"), words=("words", "sum"))
            .reset_index().sort_values(["chunks", "source"], ascending=[False, True])
        )
        if project == BENCHMARK:
            updated = datetime.fromtimestamp(INDEX_STATUS.stat().st_mtime).strftime("%d %b %Y, %H:%M") if INDEX_STATUS.exists() else "—"
        else:
            created = (projects.get_project(project) or {}).get("created", "")
            updated = created.replace("T", " ")[:16] or "—"

        c1, c2, c3, c4, c5 = st.columns(5)
        with c1:
            kpi("Files", len(files), "indexed source files")
        with c2:
            kpi("Chunks", len(index_df), "retrievable units")
        with c3:
            kpi("Languages", files["language"].nunique(), ", ".join(files["language"].value_counts().index[:3]))
        with c4:
            kpi("Words / chunk", f"{index_df['words'].mean():.0f}", f"max {index_df['words'].max()}")
        with c5:
            kpi("Last indexed", updated, "watcher status" if project == BENCHMARK else "upload time")

        st.write("")
        g1, g2 = st.columns(2, gap="medium")
        with g1:
            with st.container(key="card_lang"):
                card_title("Chunks by language")
                st.bar_chart(index_df["language"].value_counts().rename("Chunks"), height=240, color="#6366f1")
        with g2:
            with st.container(key="card_top"):
                card_title("Largest files", "By number of chunks")
                top = files.head(10).set_index("source")["chunks"].rename("Chunks")
                st.bar_chart(top, horizontal=True, height=240, color="#a855f7")

        # folder tree summary
        folders = files.assign(folder=files["source"].map(lambda s: str(Path(s).parent) if str(Path(s).parent) != "." else "(root)"))
        st.write("")
        with st.container(key="card_files"):
            card_title("Files", "Filter, then pick a file to see its chunks")
            f1, f2 = st.columns([2, 1])
            with f1:
                query = st.text_input("Filter", placeholder="Type part of a path, e.g. auth or tests", label_visibility="collapsed")
            with f2:
                langs = st.multiselect("Language", sorted(files["language"].unique()), label_visibility="collapsed",
                                       placeholder="All languages")
            view = files
            if query:
                view = view[view["source"].str.contains(query, case=False, regex=False)]
            if langs:
                view = view[view["language"].isin(langs)]
            st.dataframe(
                view.rename(columns={"source": "Path", "language": "Language", "chunks": "Chunks", "words": "Words"}),
                hide_index=True, width="stretch", height=min(38 + 35 * len(view), 360),
                column_config={"Chunks": st.column_config.ProgressColumn("Chunks", format="%d", min_value=0,
                                                                          max_value=int(files["chunks"].max()))},
            )
            with st.expander(f"📂 Folders ({folders['folder'].nunique()})"):
                st.dataframe(
                    folders.groupby("folder").agg(files=("source", "count"), chunks=("chunks", "sum")).reset_index()
                    .sort_values("chunks", ascending=False).rename(columns={"folder": "Folder", "files": "Files", "chunks": "Chunks"}),
                    hide_index=True, width="stretch",
                )

        if not view.empty:
            st.write("")
            with st.container(key="card_viewer"):
                chosen = st.selectbox("File", view["source"].tolist(), key="explorer_file")
                file_chunks = index_df[index_df["source"] == chosen].sort_values("chunk_index")
                lang = file_chunks["language"].iloc[0]
                code_lang = lang if lang in {"python", "javascript", "typescript", "json", "yaml", "markdown", "sql", "bash", "html", "css", "java", "go"} else "text"
                st.caption(f"{lang} · {len(file_chunks)} chunks · {file_chunks['words'].sum()} words")
                t1, t2 = st.tabs(["🧩 Chunks as indexed", "📄 Full file"])
                with t1:
                    for _, row in file_chunks.iterrows():
                        st.markdown(f"**Chunk {row['chunk_index']}** · {row['words']} words")
                        st.code(row["text"], language=code_lang)
                with t2:
                    path = full_file_path(project, chosen)
                    if path is None:
                        st.info("The original file is not available here; the chunks tab shows its indexed content.")
                    else:
                        st.code(path.read_text(encoding="utf-8", errors="replace"), language=code_lang, line_numbers=True)


# =========================================================================== PROJECTS
elif page == "Projects":
    page_head("Your projects", "Bring your own repository",
              "Upload a zipped project and RepoDoc will index it locally so you can ask questions about it.")

    up_col, list_col = st.columns([1.1, 1], gap="medium")
    with up_col:
        with st.container(key="card_upload"):
            card_title("Upload a project", "A .zip of your repository (GitHub's “Download ZIP” works)")
            new_name = st.text_input("Project name", placeholder="e.g. my-flask-api", max_chars=60)
            upload = st.file_uploader("Zip file", type=["zip"], label_visibility="collapsed")
            st.caption(
                f"Up to {projects.MAX_ZIP_BYTES // (1024 * 1024)} MB and {projects.MAX_FILES} source files. "
                "Only code and documentation files are kept; folders such as node_modules, venv and .git are "
                "skipped. Everything stays on this machine. Indexing runs on the CPU, so a small project takes a "
                "few minutes."
            )
            if st.button("Index project", key="index_btn", width="stretch", disabled=upload is None):
                bar = st.progress(0.0, text="Starting…")
                try:
                    entry = projects.create_project(
                        new_name or Path(upload.name).stem, upload.getvalue(),
                        progress=lambda f, msg: bar.progress(min(max(f, 0.0), 1.0), text=msg),
                    )
                    load_index.clear()
                    st.session_state["pending_project"] = entry["id"]
                    st.session_state["flash"] = (
                        f"Indexed **{entry['name']}**: {entry['files']} files, {entry['chunks']} chunks "
                        f"in {entry['index_seconds']}s ({entry['skipped']} files skipped)."
                    )
                    st.rerun()
                except projects.UploadError as exc:
                    bar.empty()
                    st.error(str(exc))
                except Exception as exc:
                    bar.empty()
                    st.error(f"Indexing failed: {exc}. Is Ollama running with nomic-embed-text pulled?")
        if "flash" in st.session_state:
            st.success(st.session_state.pop("flash"))

    with list_col:
        with st.container(key="card_list"):
            card_title("Indexed projects")
            st.markdown(
                f'<div class="ev-row"><div><b style="color:#111827">⭐ {BENCHMARK_NAME}</b>'
                '<div class="card-sub" style="margin:0">Benchmark corpus used in the paper · managed by the watcher</div></div></div>',
                unsafe_allow_html=True,
            )
            items = projects.list_projects()
            if not items:
                st.caption("No uploaded projects yet.")
            for entry in reversed(items):
                st.divider()
                a, b = st.columns([3, 1.3])
                with a:
                    st.markdown(f"**📦 {esc(entry['name'])}**")
                    st.caption(
                        f"{entry['files']} files · {entry['chunks']} chunks · "
                        f"added {entry['created'].replace('T', ' ')[:16]} UTC"
                    )
                with b:
                    if st.button("Open", key=f"open_{entry['id']}", width="stretch"):
                        st.session_state["pending_project"] = entry["id"]
                        st.session_state["pending_page"] = "Ask"
                        st.rerun()
                confirm = st.checkbox("I want to delete this project", key=f"confirm_{entry['id']}")
                if confirm and st.button("Delete permanently", key=f"danger_{entry['id']}"):
                    projects.delete_project(entry["id"])
                    load_index.clear()
                    if st.session_state.get("project_choice") == entry["id"]:
                        st.session_state["pending_project"] = BENCHMARK
                    st.rerun()
    st.info(
        "Uploaded projects are a demo feature. All results in the paper and on the Benchmark page "
        "come from the realworld-flask corpus only."
    )


# =========================================================================== BENCHMARK
elif page == "Benchmark":
    page_head("Evaluation", "Benchmark results",
              "The numbers reported in the paper, recomputed from the saved benchmark answers.")

    results_file = BASE_DIR / "benchmark" / "paper_results.json"
    if not results_file.exists():
        st.warning("Benchmark summary not found. Generate it with `python benchmark/build_paper_results.py`.")
    else:
        data = read_json(results_file)
        gen = data.get("generation", {})
        retrieval = data.get("retrieval") or {}

        def score(v):
            return f"{v:.3f}" if isinstance(v, (int, float)) else "—"

        def rate_fmt(v):
            return f"{v:.0%}" if isinstance(v, (int, float)) else "—"

        def secs(m):
            if not m or m.get("latency_mean") is None:
                return "—"
            sd = m.get("latency_sd")
            return f"{m['latency_mean']:.1f} ± {sd:.1f}" if sd is not None else f"{m['latency_mean']:.1f}"

        def table(keys, rows):
            out = []
            for label, field, fmt in rows:
                row = {"Metric": label}
                for key in keys:
                    m = gen.get(key)
                    col = m["label"] if m else key
                    if m is None:
                        row[col] = "—"
                    elif fmt == "latency":
                        row[col] = secs(m)
                    elif fmt == "rate":
                        row[col] = rate_fmt(m.get(field))
                    else:
                        row[col] = score(m.get(field))
                out.append(row)
            return pd.DataFrame(out)

        phi_v1, no_rag = gen.get("phi3_v1", {}), gen.get("phi3_no_rag", {})
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            kpi("Benchmark questions", phi_v1.get("questions", "—"), "30 answerable · 10 unanswerable")
        with k2:
            kpi("Keyword score with RAG", score(phi_v1.get("keyword_score")),
                f"vs {score(no_rag.get('keyword_score'))} without retrieval")
        with k3:
            kpi("Hit@5 (hybrid)", score((retrieval.get("hybrid") or {}).get("hit@5")),
                f"dense: {score((retrieval.get('semantic') or {}).get('hit@5'))}")
        with k4:
            kpi("Unanswerable declined", rate_fmt(phi_v1.get("abstention_strict")), "Phi-3 + RAG, strict token")
        st.caption("Computed from saved answers with one set of scoring functions; no model runs when this page loads. "
                   "Generation results come from a single run per configuration.")

        st.write("")
        with st.container(key="card_rq1"):
            card_title("RQ1 · Effect of retrieval", "Table III")
            t, c = st.columns([1.35, 1], gap="medium")
            with t:
                st.dataframe(table(["phi3_v1", "phi3_no_rag", "qwen_v1"], [
                    ("Keyword score (answerable)", "keyword_score", "score"),
                    ("Source score", "source_score", "score"),
                    ("Hit@5", "hit_at_5", "score"),
                    ("Abstention, strict", "abstention_strict", "rate"),
                    ("Abstention, lenient", "abstention_lenient", "rate"),
                    ("False refusal, strict", "false_refusal_strict", "rate"),
                    ("False refusal, lenient", "false_refusal_lenient", "rate"),
                    ("Latency, s (mean ± SD)", None, "latency"),
                    ("Median latency, s", "latency_median", "score"),
                ]), hide_index=True, width="stretch")
            with c:
                chart = pd.DataFrame({
                    gen[k]["label"]: {
                        "Keyword score": gen[k].get("keyword_score"),
                        "Abstention": gen[k].get("abstention_strict"),
                        "False refusal": gen[k].get("false_refusal_strict"),
                    }
                    for k in ("phi3_v1", "phi3_no_rag", "qwen_v1") if k in gen
                })
                if not chart.empty:
                    st.bar_chart(chart, stack=False, height=330, color=["#6366f1", "#a855f7", "#f59e0b"][: len(chart.columns)])

        st.write("")
        with st.container(key="card_rq1b"):
            card_title("RQ1 · Retrieval methods", "Table V · 30 answerable questions · latency is mean ± SD over 3 runs")
            if retrieval:
                names = {"semantic": "Dense (Nomic + Chroma)", "bm25": "BM25", "hybrid": "Hybrid (RRF)"}
                st.dataframe(pd.DataFrame([
                    {
                        "Method": names.get(method, method),
                        "Hit@1": score(m.get("hit@1")), "Hit@3": score(m.get("hit@3")),
                        "Hit@5": score(m.get("hit@5")), "Hit@10": score(m.get("hit@10")),
                        "MRR@10": score(m.get("mrr@10")), "P@5": score(m.get("p@5")),
                        "Latency (ms)": f"{m.get('latency_ms_mean_of_runs', 0):.1f} ± {m.get('latency_ms_sd_of_runs', 0):.1f}",
                    }
                    for method, m in retrieval.items()
                ]), hide_index=True, width="stretch")
            else:
                st.caption("Retrieval comparison not found. Run `python benchmark/paper_stats.py` first.")

        st.write("")
        with st.container(key="card_rq2"):
            card_title("RQ2 · Model choice and prompt refinement (v1 vs v2)", "Table VI")
            st.dataframe(table(["phi3_v1", "phi3_v2", "qwen_v1", "qwen_v2"], [
                ("Keyword score (answerable)", "keyword_score", "score"),
                ("Hit@5", "hit_at_5", "score"),
                ("Source score", "source_score", "score"),
                ("Abstention, token anywhere", "abstention_strict", "rate"),
                ("Abstention, refusal-only answer", "abstention_refusal_only", "rate"),
                ("False refusal, token anywhere", "false_refusal_strict", "rate"),
                ("False refusal, refusal-only answer", "false_refusal_refusal_only", "rate"),
                ("Latency, s (mean ± SD)", None, "latency"),
                ("Median latency, s", "latency_median", "score"),
            ]), hide_index=True, width="stretch")
            st.caption("v1: dense retrieval and the original prompt. v2: hybrid retrieval, a revised abstention "
                       "instruction and a 350-token output cap. Refusal-only means the answer is only the abstention "
                       "token or \"not shown in the evidence\".")

        st.write("")
        with st.container(key="card_lat"):
            card_title("Latency per question", "Seconds, CPU-only (i5-1235U, no GPU)")
            lat = pd.DataFrame({
                "Mean": {gen[k]["label"]: gen[k].get("latency_mean") for k in gen},
                "Median": {gen[k]["label"]: gen[k].get("latency_median") for k in gen},
            })
            if not lat.empty:
                st.bar_chart(lat, stack=False, height=280, color=["#6366f1", "#c4b5fd"])
        st.caption("Keyword score checks whether expected repository-specific terms appear in an answer; it does not "
                   "prove every statement is correct. Strict abstention looks for the exact INSUFFICIENT EVIDENCE "
                   "token; lenient also accepts phrases such as \"cannot be determined\".")


# =========================================================================== OBSERVABILITY
elif page == "Observability":
    page_head("System monitoring", "Observability", "Every question asked through the app, with timing and retrieved sources.")
    requests = [e for e in read_events() if e.get("event") == "rag_request"]

    if not requests:
        st.markdown('<div class="empty"><b>No requests logged yet</b>Ask a question to start collecting data.</div>',
                    unsafe_allow_html=True)
    else:
        names = {p["id"]: p["name"] for p in projects.list_projects()}
        ok = [r for r in requests if r.get("status") == "success"]
        lat = [(r.get("retrieval_seconds") or 0) + (r.get("generation_seconds") or 0) for r in requests]
        ret = [r.get("retrieval_seconds") or 0 for r in requests]

        c1, c2, c3, c4 = st.columns(4)
        with c1:
            kpi("Requests", len(requests), "logged")
        with c2:
            kpi("Success rate", f"{len(ok) / len(requests):.0%}", f"{len(requests) - len(ok)} failed")
        with c3:
            kpi("Avg latency", f"{sum(lat) / len(lat):.1f}s", "retrieval + generation")
        with c4:
            kpi("Avg retrieval", f"{sum(ret) / len(ret) * 1000:.0f} ms", "embedding + vector search")

        st.write("")
        a, b = st.columns([1.6, 1], gap="medium")
        with a:
            with st.container(key="card_obs_lat"):
                card_title("Latency per request", "Seconds")
                st.area_chart(pd.DataFrame({
                    "Retrieval": [r.get("retrieval_seconds") or 0 for r in requests],
                    "Generation": [r.get("generation_seconds") or 0 for r in requests],
                }, index=range(1, len(requests) + 1)), height=260, color=["#a855f7", "#6366f1"])
        with b:
            with st.container(key="card_obs_src"):
                card_title("Most retrieved files")
                counts = {}
                for r in requests:
                    for s in r.get("sources", []) or []:
                        counts[s] = counts.get(s, 0) + 1
                if counts:
                    top = pd.Series(counts).sort_values(ascending=False).head(8).rename("Retrievals")
                    st.bar_chart(top, horizontal=True, height=260, color="#6366f1")
                else:
                    st.caption("No sources logged yet.")

        st.write("")
        with st.container(key="card_obs_table"):
            card_title("Recent requests", "Newest first, last 30")
            st.dataframe(pd.DataFrame([
                {
                    "Time": str(r.get("timestamp", ""))[:19].replace("T", " "),
                    "Project": names.get(r.get("project"), BENCHMARK_NAME if not r.get("project") else "deleted project"),
                    "Model": r.get("model", "—"),
                    "Status": "✅" if r.get("status") == "success" else "❌",
                    "Retrieval (s)": round(r.get("retrieval_seconds") or 0, 2),
                    "Generation (s)": round(r.get("generation_seconds") or 0, 1),
                    "Question": r.get("question", ""),
                }
                for r in reversed(requests[-30:])
            ]), hide_index=True, width="stretch")
