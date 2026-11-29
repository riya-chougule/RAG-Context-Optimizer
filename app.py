import base64
import html
import json
from pathlib import Path
import streamlit as st
from context_surgeon.dataset import load_corpus, load_queries
from context_surgeon.generator import GroundedGenerator
from context_surgeon.reranker import CrossEncoderReranker
from context_surgeon.retrievers.bm25 import BM25Retriever
from context_surgeon.retrievers.dense import DenseRetriever
from context_surgeon.retrievers.hybrid import HybridRetriever
from context_surgeon.surgeon import ContextSurgeon

st.set_page_config(
    page_title="RAG Context Surgeon",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def _get_banner_css() -> str:
    banner_path = Path("assets/hero_banner.png")
    if banner_path.exists():
        b64 = base64.b64encode(banner_path.read_bytes()).decode("utf-8")
        return f"""
        background-image: linear-gradient(90deg, rgba(8, 13, 20, 0.88) 0%, rgba(8, 13, 20, 0.62) 55%, rgba(8, 13, 20, 0.25) 100%),
                          url("data:image/png;base64,{b64}");
        background-size: cover;
        background-position: center right;
        """
    return "background: linear-gradient(135deg, rgba(15, 118, 110, 0.22) 0%, rgba(15, 23, 42, 0.85) 60%, rgba(6, 78, 59, 0.25) 100%);"


HERO_BG_CSS = _get_banner_css()

# --- Executive Business Theme & Sidebar Removal ---
st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

    html, body, [class*="css"] {{
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
    }}

    /* Completely hide sidebar & collapse toggle */
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {{
        display: none !important;
    }}

    /* Clean dark executive canvas */
    .stApp {{
        background: radial-gradient(circle at 50% 0%, #0d1d22 0%, #090d13 48%, #06090d 100%);
        color: #E2E8F0;
    }}

    /* Center main content container */
    .block-container {{
        max-width: 1460px !important; width: 92% !important;
        padding-top: 2.2rem !important;
        padding-bottom: 3rem !important;
    }}

    /* Hero Banner with Background Image Overlay */
    .hero-box {{
        {HERO_BG_CSS}
        border: 1px solid rgba(94, 234, 212, 0.30);
        border-radius: 16px;
        padding: 2.3rem 2.6rem;
        margin-bottom: 1.4rem;
        box-shadow: 0 14px 40px rgba(0, 0, 0, 0.45);
    }}
    .hero-top {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
        margin-bottom: 0.45rem;
    }}
    .hero-title {{
        font-size: 2.15rem;
        font-weight: 700;
        background: linear-gradient(90deg, #FFFFFF 0%, #5EEAD4 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin: 0;
        letter-spacing: -0.025em;
        text-shadow: 0 2px 12px rgba(0, 0, 0, 0.35);
    }}
    .hero-badge {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.74rem;
        color: #99F6E4;
        background: rgba(9, 15, 24, 0.78);
        backdrop-filter: blur(6px);
        border: 1px solid rgba(94, 234, 212, 0.35);
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
    }}
    .hero-sub {{
        color: #CBD5E1;
        font-size: 0.98rem;
        margin: 0 0 1.15rem 0;
        line-height: 1.5;
        max-width: 720px;
    }}
    .pipeline-pills {{
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
        align-items: center;
    }}
    .pill {{
        background: rgba(9, 15, 24, 0.82);
        backdrop-filter: blur(6px);
        border: 1px solid rgba(94, 234, 212, 0.30);
        color: #99F6E4;
        padding: 0.28rem 0.75rem;
        border-radius: 999px;
        font-size: 0.77rem;
        font-family: 'JetBrains Mono', monospace;
    }}
    .pill-arrow {{
        color: #64748B;
        font-size: 0.9rem;
    }}

    /* Primary Run Button */
    button[kind="primary"] {{
        background: linear-gradient(135deg, #0D9488 0%, #0F766E 100%) !important;
        color: #FFFFFF !important;
        border: 1px solid #2DD4BF !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.52rem 1.1rem !important;
        box-shadow: 0 4px 14px rgba(13, 148, 136, 0.35) !important;
        transition: all 0.2s ease !important;
    }}
    button[kind="primary"]:hover {{
        background: linear-gradient(135deg, #14B8A6 0%, #0D9488 100%) !important;
        box-shadow: 0 6px 20px rgba(20, 184, 166, 0.5) !important;
    }}

    /* Light Teal Clear Button */
    button[kind="secondary"] {{
        background-color: #CCFBF1 !important;
        color: #0F766E !important;
        border: 1px solid #5EEAD4 !important;
        border-radius: 10px !important;
        font-weight: 600 !important;
        padding: 0.52rem 1rem !important;
        transition: all 0.2s ease !important;
    }}
    button[kind="secondary"]:hover {{
        background-color: #99F6E4 !important;
        color: #115E59 !important;
        border-color: #2DD4BF !important;
    }}

    /* Unified KPI Cards (All 4 identical color & border) */
    .kpi-card {{
        background: rgba(15, 23, 42, 0.82);
        border: 1px solid rgba(94, 234, 212, 0.24);
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        margin-top: 0.4rem;
        margin-bottom: 0.85rem;
    }}
    .kpi-label {{
        font-size: 0.74rem;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #94A3B8;
        margin-bottom: 0.25rem;
    }}
    .kpi-value {{
        font-size: 1.65rem;
        font-weight: 700;
        color: #F8FAFC;
        line-height: 1.15;
    }}
    .kpi-badge {{
        display: inline-block;
        margin-left: 0.45rem;
        padding: 0.14rem 0.52rem;
        font-size: 0.78rem;
        font-weight: 600;
        border-radius: 999px;
        background: rgba(16, 185, 129, 0.18);
        color: #34D399;
        border: 1px solid rgba(52, 211, 153, 0.35);
        vertical-align: middle;
    }}

    /* Answer & Warning Cards */
    .answer-card {{
        background: linear-gradient(135deg, rgba(6, 78, 59, 0.45) 0%, rgba(15, 23, 42, 0.92) 100%);
        border: 1px solid rgba(52, 211, 153, 0.45);
        border-left: 4px solid #10B981;
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin: 0.65rem 0 0.45rem 0;
    }}
    .warning-card {{
        background: linear-gradient(135deg, rgba(120, 53, 15, 0.35) 0%, rgba(15, 23, 42, 0.92) 100%);
        border: 1px solid rgba(251, 191, 36, 0.42);
        border-left: 4px solid #F59E0B;
        border-radius: 12px;
        padding: 1.15rem 1.35rem;
        margin: 0.65rem 0 0.45rem 0;
    }}
    .answer-header {{
        font-size: 0.76rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        margin-bottom: 0.35rem;
    }}
    .answer-body {{
        font-size: 1.03rem;
        color: #F1F5F9;
        line-height: 1.55;
    }}
    .telemetry-bar {{
        font-family: 'JetBrains Mono', monospace;
        font-size: 0.78rem;
        color: #94A3B8;
        margin-bottom: 1.2rem;
    }}

    /* Tabs styling */
    .stTabs [data-baseweb="tab-list"] {{
        gap: 0.6rem;
        border-bottom: 1px solid rgba(148, 163, 184, 0.16);
        margin-bottom: 0.75rem;
    }}
    .stTabs [data-baseweb="tab"] {{
        border-radius: 8px 8px 0 0;
        padding: 0.55rem 1.1rem;
        font-weight: 600;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_engine():
    corpus = load_corpus()
    queries = load_queries()
    dense = DenseRetriever(corpus)
    bm25 = BM25Retriever(corpus)
    hybrid = HybridRetriever(dense=dense, bm25=bm25, rrf_k=60, candidate_k=30)
    reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L-6-v2")
    surgeon = ContextSurgeon(reranker=reranker.model, embedder=dense.model)
    generator = GroundedGenerator(model="gpt-4o-mini")
    return corpus, queries, hybrid, reranker, surgeon, generator


def clear_custom_query():
    st.session_state["custom_q_input"] = ""


corpus, queries, hybrid, reranker, surgeon, generator = load_engine()

# --- Centered Hero Header with Background Visual ---
st.markdown(
    """
    <div class="hero-box">
        <div class="hero-top">
            <div class="hero-title">🩺 RAG Context Surgeon</div>
        </div>
        <div class="hero-sub">Surgical context compression for enterprise RAG—delivering faster, grounded answers at a fraction of the token cost.</div>
        <div class="pipeline-pills">
            <span class="pill">1. Hybrid RRF (Dense + BM25)</span>
            <span class="pill-arrow">→</span>
            <span class="pill">2. Cross-Encoder + Bridge Boost</span>
            <span class="pill-arrow">→</span>
            <span class="pill">3. Context Surgeon Pruning</span>
            <span class="pill-arrow">→</span>
            <span class="pill">4. Grounded GPT-4o-mini</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_live, tab_bench = st.tabs(["🔬 Live Context Surgery", "📊 Empirical Benchmarks"])

with tab_live:
    with st.container(border=True):
        sample_options = [q.text for q in queries[:25]]
        selected_q = st.selectbox("Benchmark multi-hop query:", sample_options)

        custom_q = st.text_input(
            "Custom query (overrides dropdown when filled):",
            key="custom_q_input",
            placeholder="Enter a multi-hop or factual question...",
        )

        active_query = custom_q.strip() if custom_q.strip() else selected_q

        opt_col, run_col, clear_col = st.columns([3.8, 1.4, 0.8], vertical_alignment="center")
        with opt_col:
            run_llm = st.checkbox(
                "Generate grounded answer with gpt-4o-mini",
                value=True,
                help="Uncheck to run 100% locally with zero OpenAI API calls.",
            )
        with run_col:
            run_clicked = st.button("Run Context Surgeon", type="primary", width="stretch")
        with clear_col:
            st.button("Clear", on_click=clear_custom_query, width="stretch")

    if run_clicked:
        with st.spinner("Running hybrid search, bridge reranking, and sentence surgery..."):
            hybrid_docs = hybrid.retrieve(active_query, top_k=10)
            reranked_docs = reranker.rerank(active_query, hybrid_docs, top_k=6)
            surg_out = surgeon.operate("live", active_query, reranked_docs)

        savings_pct = (
            (1 - surg_out.compressed_tokens / max(surg_out.original_tokens, 1)) * 100
        )

        # Unified KPI Row (Same color and border across all 4 cards)
        k1, k2, k3, k4 = st.columns(4)
        with k1:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Reranked Input (Top-6)</div>
                    <div class="kpi-value">{surg_out.original_tokens} <span style="font-size:0.9rem;color:#94A3B8;font-weight:400;">tok</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k2:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Surgeon Output</div>
                    <div class="kpi-value">{surg_out.compressed_tokens} <span style="font-size:0.9rem;color:#94A3B8;font-weight:400;">tok</span><span class="kpi-badge">-{savings_pct:.1f}%</span></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k3:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Sentences Pruned</div>
                    <div class="kpi-value">{surg_out.pruned_sentences}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with k4:
            st.markdown(
                f"""
                <div class="kpi-card">
                    <div class="kpi-label">Duplicates Removed</div>
                    <div class="kpi-value">{surg_out.removed_duplicates}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        if run_llm:
            with st.spinner("Synthesizing grounded answer with gpt-4o-mini..."):
                gen = generator.generate(active_query, surg_out.compressed_context)

            safe_answer = html.escape(gen.answer)
            if gen.sufficient_evidence:
                st.markdown(
                    f"""
                    <div class="answer-card">
                        <div class="answer-header" style="color:#34D399;">✓ Grounded Answer</div>
                        <div class="answer-body">{safe_answer}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                st.markdown(
                    f"""
                    <div class="warning-card">
                        <div class="answer-header" style="color:#FBBF24;">⚠ Insufficient Evidence in Benchmark Corpus</div>
                        <div class="answer-body">{safe_answer}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            cited = ", ".join(gen.cited_titles) if gen.cited_titles else "None"
            st.markdown(
                f'<div class="telemetry-bar">Cited: {html.escape(cited)}  |  Prompt Tokens: {gen.prompt_tokens}  |  API Cost: ${gen.cost_usd:.6f}  |  LLM Latency: {gen.latency_ms:.0f} ms</div>',
                unsafe_allow_html=True,
            )

        # Native Streamlit Containers (Zero raw HTML in context panels)
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Compressed Sticky Notes (Sent to LLM)")
            with st.container(height=520, border=True):
                for sdoc in surg_out.selected_documents:
                    title = sdoc.document.title or "Untitled"
                    with st.container(border=True):
                        st.markdown(f"**{title}**")
                        st.write(sdoc.document.text)

        with col2:
            st.markdown("#### Raw Hybrid Top-10 Baseline")
            with st.container(height=520, border=True):
                for hdoc in hybrid_docs:
                    title = hdoc.document.title or "Untitled"
                    with st.container(border=True):
                        st.markdown(f"**#{hdoc.rank} {title}**")
                        st.write(hdoc.document.text)

with tab_bench:
    st.subheader("1. Retrieval & Compression Benchmark (150 Multi-Hop Queries)")
    st.markdown(
        """
| Strategy | Recall | All-Hops | Precision | Avg Tokens | Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **A. Dense (top-10)** | 0.943 | 0.893 | 0.189 | 998.2 (+5.0%) | 16.7 ms |
| **B. BM25 (top-10)** | 0.877 | 0.767 | 0.175 | 898.2 (-5.6%) | 40.0 ms |
| **C. Hybrid RRF (top-10)** | **0.947** | **0.900** | 0.189 | 951.1 (baseline) | 57.0 ms |
| **D. Hybrid + Rerank (top-5)** | 0.937 | 0.880 | 0.375 | 480.2 (-49.5%) | 113.2 ms |
| **E. Context Surgeon** | 0.877 | 0.760 | **0.803** | **165.0 (-82.6%)** | 179.3 ms |
        """
    )

    st.subheader("2. End-to-End LLM Benchmark (30 Multi-Hop Queries | gpt-4o-mini)")
    st.markdown(
        """
| Pipeline | Accuracy | Avg Score | Prompt Tokens | Total Cost (30q) | LLM Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Hybrid_Top10** | 90.0% | 4.73 / 5 | 1,107.9 | $0.0059 | 1,208.9 ms |
| **Context_Surgeon (v1)** | 73.3% | 4.33 / 5 | 306.9 (-72.3%) | $0.0022 | 1,099.8 ms |
| **Context_Surgeon (v2 — Lead + Top-2)** | **83.3%** | **4.60 / 5** | **417.4 (-62.3%)** | **$0.0028 (-52.5%)** | **1,178.7 ms** |
        """
    )

    results_file = Path("data/benchmark/e2e_results.json")
    if results_file.exists():
        st.subheader("3. Per-Query LLM Judge Inspection")
        records = json.loads(results_file.read_text(encoding="utf-8"))
        st.dataframe(
            [
                {
                    "Question": r["question"],
                    "Hybrid Score": r["hybrid_score"],
                    "Surgeon Score": r["surgeon_score"],
                    "Hybrid Tokens": r["hybrid_prompt_tokens"],
                    "Surgeon Tokens": r["surgeon_prompt_tokens"],
                    "Surgeon Answer": r["surgeon_answer"],
                }
                for r in records
            ],
            width="stretch",
        )
