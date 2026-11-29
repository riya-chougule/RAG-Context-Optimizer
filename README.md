# 🩺 RAG Context Surgeon (`RAG-Context-Optimizer`)

[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/UI-Streamlit-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![uv](https://img.shields.io/badge/Package%20Manager-uv-DE5FE9)](https://docs.astral.sh/uv/)
[![Benchmark](https://img.shields.io/badge/Benchmark-BEIR%20%2F%20HotpotQA-0D9488)](https://huggingface.co/datasets/BeIR/hotpotqa)

**Surgical context compression for enterprise RAG—delivering faster, grounded answers at a fraction of the token cost.**

`RAG Context Surgeon` is an evaluation-driven retrieval and context-optimization engine engineered for **multi-hop Question Answering**. Rather than stuffing noisy top-$k$ passages into an LLM prompt, the pipeline combines **Hybrid Reciprocal Rank Fusion (RRF)**, **entity-bridge Cross-Encoder reranking**, and **extractive sentence-level pruning** to isolate high-signal evidence—cutting prompt tokens by **62%+** while preserving multi-hop reasoning accuracy and strict hallucination guardrails.

---

## ✨ Key Features

- **Hybrid RRF Retrieval (Dense + Lexical):** Fuses semantic dense vectors (`BAAI/bge-small-en-v1.5` via FAISS) with exact keyword matching (`BM25Okapi`) using Reciprocal Rank Fusion ($k=60$) to achieve **94.7% recall** across multi-hop queries.
- **Multi-Hop Entity-Bridge Reranking:** Solves a primary failure mode of single-pass cross-encoders where 2nd-hop documents lack lexical overlap with the initial query. Automatically detects entity titles referenced inside top-ranked seed passages and boosts matching candidates (`+4.5` logit boost) so 2nd-hop evidence survives reranking.
- **Extractive Context Surgeon Engine:**
  - **Semantic Deduplication:** Removes near-duplicate passages via cosine similarity filtering ($\ge 0.85$).
  - **Adaptive Relevance Gating:** Protects critical lead and bridge sentences while scoring individual sentences with the Cross-Encoder.
  - **Sentence-Level Pruning:** Slices out off-topic filler sentences while preserving 100% grammatical integrity.
- **Zero-Hallucination Abstention Guardrail:** Uses structured JSON generation (`gpt-4o-mini`) with explicit source title citations and evidence verification—abstaining cleanly when the retrieved corpus lacks sufficient facts instead of guessing from parametric memory.
- **Interactive Executive Dashboard (`Streamlit`):** Side-by-side visual inspection comparing **Compressed Sticky Notes (Sent to LLM)** against the **Raw Hybrid Top-10 Baseline**, complete with real-time token reduction metrics, pruned sentence counts, duplicate removal stats, and per-query API cost telemetry.
- **100% Local Compression Mode:** Toggle off LLM generation in the UI or run the pipeline programmatically to benchmark retrieval, reranking, and sentence compression locally with zero external API calls.

---

<img width="1440" height="689" alt="Screenshot 2026-11-28 at 5 49 48 PM" src="https://github.com/user-attachments/assets/00143a46-f2e7-4681-b8ef-7cdd106b484d" />

<img width="1440" height="900" alt="Screenshot 2026-11-28 at 6 04 11 PM" src="https://github.com/user-attachments/assets/e49a0f84-2d60-4dff-9d09-80edaeb15567" />

<img width="1440" height="900" alt="Screenshot 2026-11-28 at 6 04 24 PM" src="https://github.com/user-attachments/assets/41ac69db-0136-485c-af33-49f9b9bcbb4c" />


<img width="1440" height="900" alt="Screenshot 2026-11-28 at 6 05 09 PM" src="https://github.com/user-attachments/assets/03a2bbb5-c8db-4302-9bf5-4a8036f98dd2" />


## 🏗️ System Architecture

<img width="2752" height="1536" alt="Gemini_Generated_Image_5payup5payup5pay" src="https://github.com/user-attachments/assets/27e29e01-8461-409a-9e8f-ad813be117d0" />


## Repository Structure
```
RAG-Context-Optimizer/
├── app.py                              # Interactive Streamlit executive dashboard
├── pyproject.toml                      # Project dependencies and uv configuration
├── uv.lock                             # Deterministic dependency lockfile
├── assets/
│   └── hero_banner.png                 # Custom visual banner for the Streamlit UI
├── data/
│   └── benchmark/
│       ├── corpus.jsonl                # 15,002 HotpotQA benchmark passages
│       ├── queries.jsonl               # Multi-hop evaluation queries & ground-truth hops
│       └── e2e_results.json            # Per-query LLM judge scores, tokens, and latency logs
├── scripts/
│   ├── build_benchmark.py              # Builds the HotpotQA corpus & multi-hop query set
│   ├── eval_retrieval.py               # Evaluates Dense, BM25, Hybrid, Rerank & Surgeon metrics
│   └── eval_e2e.py                     # Runs end-to-end LLM generation & GPT judge scoring
└── src/
    └── context_surgeon/
        ├── __init__.py
        ├── schemas.py                  # Pydantic data models for documents, scores & outputs
        ├── dataset.py                  # Corpus and query loaders
        ├── retrievers/
        │   ├── dense.py                # FAISS + sentence-transformers dense retriever
        │   ├── bm25.py                 # BM25Okapi lexical retriever
        │   └── hybrid.py               # Reciprocal Rank Fusion (RRF) hybrid retriever
        ├── reranker.py                 # Cross-Encoder reranker with multi-hop bridge booster
        ├── surgeon.py                  # Extractive sentence pruning & deduplication engine
        └── generator.py                # Grounded OpenAI answer generator & abstention check
```

## 🚀 Quick Start

### Prerequisites
- **Python 3.12+**
- **[`uv`](https://docs.astral.sh/uv/)** package manager
- **OpenAI API Key** *(optional — required only when generating grounded answers with `gpt-4o-mini`)*

### 1. Clone the Repository & Install Dependencies
```bash
git clone [https://github.com/riya-chougule/RAG-Context-Optimizer.git](https://github.com/riya-chougule/RAG-Context-Optimizer.git)
cd RAG-Context-Optimizer
uv sync
```

2. Configure Your OpenAI API Key (Optional)
``` Bash
export OPENAI_API_KEY="sk-your-openai-api-key"
(Skip this step if you want to run the UI in 100% local zero-API compression mode.)
```

3. Launch the Interactive Dashboard
```Bash
uv run streamlit run app.py
Open http://localhost:8501 in your browser to test benchmark multi-hop queries or custom questions side by side.
```

4. Run Offline Evaluation Benchmarks (Optional)
``` Bash
# Run retrieval & token compression benchmark across 150 multi-hop queries
uv run python scripts/eval_retrieval.py
```

# Run end-to-end LLM accuracy & cost benchmark across 30 queries
```
uv run python scripts/eval_e2e.py
```


## 🛠️ Tech Stack

| Layer | Technologies |
|---|---|
| **Dense Retrieval & Embeddings** | `sentence-transformers` (BAAI/bge-small-en-v1.5), `faiss-cpu`, `torch` |
| **Lexical & Hybrid Fusion** | `rank-bm25` (BM25Okapi), Reciprocal Rank Fusion (RRF) |
| **Reranking & Compression** | Cross-Encoder (`cross-encoder/ms-marco-MiniLM-L-6-v2`), Custom Entity-Bridge, Extractive Sentence Pruning, `tiktoken` |
| **LLM Generation & Evaluation** | OpenAI API (`gpt-4o-mini`), `pydantic`, BEIR / HotpotQA Benchmark Suite |
| **Frontend & Tooling** | `streamlit`, `uv`, `numpy`, `Pillow`, Python 3.12 |
