# UniAudit DE — German University Admission Pre-Check & Bilingual Regulation RAG (DE / EN)

[![CI](https://github.com/HarshaBalumuri/uniaudit-de/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshaBalumuri/uniaudit-de/actions/workflows/ci.yml) ![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white) ![Qdrant](https://img.shields.io/badge/Qdrant-v1.12.1-DC244C) ![Tests 10/10](https://img.shields.io/badge/Pytest-10%2F10%20Passing-2ea44f) ![Faithfulness 0.9855](https://img.shields.io/badge/RAGAS%20Faithfulness-0.9855-2ea44f) ![Refusal Accuracy 100%](https://img.shields.io/badge/Trap%20Refusal-100%25%20%286%2F6%29-2ea44f)

**UniAudit DE (`v1.1`)** is a production-style **Deterministic Admission Pre-Check Auditor + Cross-Lingual German–English RAG Assistant** built for international (especially Indian B.Tech) applicants targeting German CS/AI Master's programmes:

* **Saarland University** — M.Sc. Data Science and Artificial Intelligence (DSAI)
* **TU Darmstadt** — M.Sc. Artificial Intelligence and Machine Learning (PO 2023)
* **RWTH Aachen University** — M.Sc. Data Science (PO 2018 / `2025/337` & GER `2026/085`)

It strictly separates **objective numeric/document eligibility checks** (evaluated in pure Python with **zero LLM math**) from **bilingual regulation Q&A** (grounded in audited official university PDFs with table-aware chunking, Qdrant metadata filtering, multi-turn follow-up resolution, live `[source, p. X]` verification, and honest refusal).

---

## Live Application Preview

> **Demo Video (60s):** [Watch UniAudit DE Live Walkthrough on Loom](https://www.loom.com/share/ea3108cfccfe4ec7aadce651aa1e6f5c)

### 1. Student Profile & Standardized Test Input Form

![UniAudit DE Pre-Check Input Form](assets/precheck_form.png)

### 2. Deterministic Multi-University Comparison & Exportable Audit

![UniAudit DE Side-by-Side Comparison](assets/precheck_comparison.png)

### 3. Per-Rule Citation Audit & "Ask Chat →" Bridge

![UniAudit DE Per-Rule Audit](assets/precheck_rule_audit.png)

### 4. Grounded Regulation Q&A with Live Citation Verification

![UniAudit DE Regulation Q&A Chat](assets/bilingual_rag_chat.png)

---

## System Architecture

```mermaid
flowchart LR
    UI["UniAudit DE — Streamlit UI (app.py :8501)<br/>• Tab 1: Pre-Check Auditor + .md Export<br/>• Tab 2: DE/EN Chat + PDF Filter<br/>• 'Ask Chat →' Rule Bridge"]

    API["FastAPI Backend (api.py :8000, v1.1)<br/>CORS Allowlist • Per-IP Rate Limiter (429) • Pydantic Validation (422)"]

    RC["Deterministic Rule Engine<br/>(rule_checker.py + rules/*.json)<br/>Zero LLM math • 4 UNVERIFIED guardrails"]

    RW["Multi-Turn Query Rewriter<br/>(rag_answer.py)"]
    QD["Qdrant Dense Search<br/>(BAAI/bge-m3 + Source Filter)"]
    BM["BM25 Lexical Search<br/>(Technical DE/EN Tokenizer)"]
    RRF["Reciprocal Rank Fusion<br/>(RRF k=60)"]
    RR["Cross-Encoder Reranker<br/>(BAAI/bge-reranker-v2-m3)"]
    LLM["Gemini Grounded Generator<br/>+ Live [source, p. X] Verifier"]

    UI -- "POST /precheck" --> API --> RC
    UI -- "POST /ask" --> API --> RW
    RW --> QD & BM
    QD & BM --> RRF --> RR --> LLM
```

---

## Key Engineering Highlights

1. **Deterministic Pre-Check Auditor (`rule_checker.py` + `rules/*.json`):**
   * Evaluates objective criteria (IELTS/TOEFL/PTE cutoffs, RWTH GRE percentiles, Saarland's explicit no-MOI rule, APS certificate, referee forms, TU Darmstadt's single-CS-track rule) in **pure Python**—zero LLM arithmetic.
   * Enforces **4 strict `UNVERIFIED` guardrails**: committee/equivalence reviews, unconverted Indian CGPA/credits, missing student inputs, and criteria absent from the uploaded PDFs **always** return `UNVERIFIED` rather than guessing.
   * Features one-click **Download Audit Report (`.md`)** export and an **`Ask Chat →`** bridge button on every `NOT_MET` / `UNVERIFIED` rule that jumps straight to the Chat tab with that university's PDF filtered.
2. **Table-Aware Ingestion & 3-Stage Bilingual RAG Pipeline (`DE ↔ EN`):**
   * **Table-Aware PDF Chunking (`ingest.py`, v1.1):** Preserves multi-row admission tables intact up to `1400` chars (selected over `800` chars via retrieval ablation) and automatically re-attaches active section and table headers to continuation chunks if a large table splits.
   * **Qdrant** cosine vector search (`BAAI/bge-m3`) + technical DE/EN **BM25** lexical search + **Reciprocal Rank Fusion (RRF)** + **`BAAI/bge-reranker-v2-m3`** cross-encoder reranking.
   * Supports **Qdrant + BM25 PDF metadata filtering**, **multi-turn follow-up query resolution**, single-page `[source, p. X]` inline citations, strict reply-language matching, live regex citation verification, and honest refusal on near-miss traps.
3. **Production Hardening, Corpus Hygiene & Automated CI (`v1.1`):**
   * **API Security (`api.py`):** Environment-configured **CORS allowlist** (`CORS_ORIGINS`, no wildcard default), built-in per-IP sliding-window **rate limiting** (`RATE_LIMIT_PER_MIN`, HTTP `429`), and strict Pydantic validation (HTTP `422`).
   * **Corpus Hygiene Auditing:** Excludes superseded Examination Regulations, blank template appendices (`GER 2026/085` pp. 32–64), outdated portal screenshots (a 2021 RWTH guide listing IELTS 5.5 vs. GER `2026/085`'s binding IELTS 6.0), and bundled unrelated degrees (TU Darmstadt `SB 2023-IV` M.Sc. Mechanics B2/MOI rules).
   * **Automated Testing & CI (`tests/test_core.py`):** **10 fast, zero-GPU `pytest` tests** covering boundary values (`IELTS`, `GRE-QR/AW`, referee counts), `UNVERIFIED` guardrails, table-aware header preservation, citation/refusal checks, and FastAPI `TestClient` integration (`200` / `422` / `429`) running automatically on GitHub Actions.

---

## Verified Benchmark Results

### 1. German University Regulations Suite (30 Verified Questions — `v1.1`, `table_max_chars=1400`)

Evaluated across **Saarland DSAI**, **TU Darmstadt AI & ML**, and **RWTH Aachen Data Science** (`12 EN→EN`, `12 DE→EN` cross-lingual, `6` near-miss unanswerable traps; `40` table-aware chunks).

#### Retrieval Ablation (`evaluate_step5.py --rebuild-qdrant`)

| Pipeline Stage | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Qdrant Dense** (`bge-m3`) | `50.0%` | `75.0%` | `91.7%` | `0.6576` | `1 ms` |
| **2. Qdrant + BM25 (RRF)** | `37.5%` | `87.5%` | `95.8%` | `0.6319` | `1 ms` |
| **3. Hybrid + `bge-reranker-v2-m3`** | **`87.5%`** | **`100.0%`** | **`100.0%`** | **`0.9306`** | `944 ms` *(RTX 4060)* |

* **`+37.5 pp` Hit@1** over dense search (`50.0%` → `87.5%`), **`100.0%` Hit@3**, and **`91.7%` Cross-Lingual `DE → EN` Hit@1** (`11/12` ranked `#1`, zero misses).

#### End-to-End Evaluation (`evaluate_ragas.py --all` — Deterministic + RAGAS 0.4.3)

| Metric | Score | Details |
| :--- | :---: | :--- |
| **Refusal Accuracy (near-miss traps)** | **`100.0%`** | `6/6` refused honestly (TU Darmstadt GRE/GATE cutoffs, RWTH APS timing, TU Munich) |
| **Answer Rate (answerable)** | **`95.8%`** | `23/24` answered (`1` conservative false refusal on `uni_de_09`) |
| **Language Match Accuracy** | **`100.0%`** | `30/30` matched exact query language (`DE` / `EN`) |
| **Citation Presence Rate** | **`100.0%`** | All answered queries contained `>=1` `[source, p. X]` inline citation |
| **Citation Page Validity** | **`95.1%`** | **`58/61`** inline `[source, p. X]` tags verified in retrieved context |
| **RAGAS `Faithfulness`** | **`0.9855`** | `n=23` (`1.0000` on `DE→EN`, `0.9722` on `EN→EN`) |
| **RAGAS `Answer Relevancy` (`bge-m3`)** | **`0.7967`** | `n=24` (`0.8042` on `DE→EN`, `0.7892` on `EN→EN`) |
| **RAGAS `Context Precision` (no-ref)** | **`0.8336`** | `n=23` (`0.8685` on `EN→EN`, `0.7955` on `DE→EN`) |

#### Chunking Hyperparameter Ablation (`v1.0` vs. `v1.1`)

| Version / Config | Chunks | Hit@1 (Rerank) | MRR@5 | `DE → EN` Hit@1 | Context Precision | Faithfulness | Citation Validity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v1.0`** (fixed `800`-char) | — | `87.5%` | `0.9375` | `91.7%` | `0.8217` | `1.0000` | `100.0%` (`56/56`) |
| **`v1.1` @ `1400`** *(selected)* | `40` | **`87.5%`** | **`0.9306`** | **`91.7%`** | **`0.8336`** | `0.9855` | `95.1%` (`58/61`) |
| **`v1.1` @ `800`** *(discarded)* | `42` | `83.3%` | `0.9097` | `83.3%` | — | — | — |

---

### 2. Domain Generalization Benchmark — Technical Manuals (52 Questions)

Tested on the exact same pipeline over `BSI TR-02102-1` (99 pp. German) and `FRITZ!Box 7690 Manual` (273 pp. English; `1,134` chunks):

* **Retrieval Ablation:** `Hit@1` improved **`60.0%` → `82.5%`** (`+22.5 pp`), `Hit@5` reached **`97.5%`**, `MRR@5` improved **`0.7225` → `0.8800`**, and `EN → DE` Hit@1 jumped **`50.0%` → `90.0%`**.
* **End-to-End RAGAS (16-Q balanced subset):** `Refusal: 100.0%`, `Language Match: 100.0%`, `Citation Validity: 96.5%`, `Faithfulness: 0.9167`, `Answer Relevancy: 0.9215`.

### Error Analysis & Ablation Insights (`v1.1`)

* **Why `table_max_chars=1400` beat `800`:** Tightening table chunks to `800` chars split Saarland's p. 2 table, pushing `uni_de_02` from `#1 → #2` and dropping `DE → EN` Hit@1 from `91.7% → 83.3%` (`MRR@5: 0.9306 → 0.9097`). Keeping `1400` chars raised **Context Precision** (`0.8217 → 0.8336`) while preserving **`87.5%` Hit@1 / `100.0%` Hit@3**.
* **Root Cause of `uni_de_09` Conservative Refusal:** `pypdf` extracts LaTeX tables without `|` column delimiters, and the cross-encoder ranked RWTH `p. 4` (`0.424`, which discusses the outdated IELTS 5.5 vs. 6.0 corpus-hygiene warning) ahead of `p. 2` (`0.213`).
* **Near-Miss Trap Score Overlap:** Because the guides explicitly document *which* rules are missing (e.g., TU Darmstadt GRE cutoffs on `p. 4`), the reranker assigns high scores to trap queries—demonstrating why retrieval thresholds alone are insufficient and LLM-level grounded refusal is essential.

---

## API Endpoints (`FastAPI`)

| Method | Endpoint | Description |
| :---: | :--- | :--- |
| `GET` | `/health` | Live readiness, CUDA/CPU device, loaded models, chunk count & rule sets |
| `GET` | `/sources` | Indexed PDF filenames, chunk counts, and page ranges |
| `GET` | `/programmes` | Loaded deterministic university admission rule sets |
| `POST` | `/precheck` | Deterministic Python admission pre-check across all 3 universities *(rate-limited)* |
| `POST` | `/ask` | Hybrid RAG Q&A with optional PDF filter, follow-up rewriting & citation check *(rate-limited)* |

---

## Repository Structure

```text
uniaudit-de/
├── data_uni/                 # Audited university reference guides (Saarland, TU Darmstadt, RWTH)
├── rules/                    # Verified structured admission rule JSONs (generated by setup_rules.py)
├── tests/test_core.py        # 10 offline pytest unit & FastAPI TestClient integration tests
├── .github/workflows/ci.yml  # GitHub Actions CI running pytest -v on push / PR
├── ingest.py                 # v1.1 table-aware PDF extractor & header-preserving chunker
├── retrieve.py               # BAAI/bge-m3 embedding cache builder & dense baseline
├── hybrid_retrieve.py        # Persistent Qdrant + technical DE/EN BM25 + RRF + bge-reranker-v2-m3
├── rag_answer.py             # Language detector, follow-up rewriter & grounded Gemini generator
├── rule_checker.py           # Pure-Python deterministic multi-university pre-check engine
├── setup_rules.py            # Reproducible generator for rules/*.json
├── api.py                    # Hardened FastAPI backend (CORS allowlist, rate limiter, Pydantic)
├── app.py                    # Streamlit two-tab UI (Pre-Check Auditor + Regulation Q&A Chat)
├── eval_uni_dataset.json     # 30 hand-verified university questions (EN, DE→EN, near-miss traps)
├── evaluate_step5.py         # 3-stage retrieval ablation evaluator
├── evaluate_ragas.py         # Deterministic contract checks + RAGAS 0.4.3 evaluator
├── Dockerfile                # Python 3.11 container image
└── docker-compose.yml        # Pinned Qdrant v1.12.1 + healthchecked API & Streamlit stack
```

---

## Quickstart (Local Python)

```powershell
# 1. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt
pip install pytest httpx

# 3. Configure environment variables
Copy-Item .env.example .env
# Edit .env and paste your GEMINI_API_KEY

# 4. Generate verified rule JSONs & build table-aware university vector index
python setup_rules.py
python ingest.py data_uni/ --output chunks_uni.json
python retrieve.py --chunks chunks_uni.json --embeddings embeddings_uni.npy --rebuild --query "test"

# 5. Run offline unit & API integration tests (10/10)
pytest -v

# 6. Start FastAPI backend (Terminal 1)
# (Delete qdrant_uni_db/ first if upgrading from an older chunks file of the same length)
$env:CHUNKS_PATH="chunks_uni.json"; $env:EMBEDDINGS_PATH="embeddings_uni.npy"; $env:QDRANT_PATH="qdrant_uni_db"; $env:RULES_DIR="rules"
uvicorn api:app --host 127.0.0.1 --port 8000

# 7. Start Streamlit UI (Terminal 2)
streamlit run app.py
```

Open **`http://localhost:8501`** for **UniAudit DE** and **`http://127.0.0.1:8000/docs`** for the interactive OpenAPI/Swagger documentation.

## Running with Docker Compose

```powershell
docker compose up --build
```

Starts three healthchecked services: **Qdrant (`v1.12.1`)** (`:6333`), **FastAPI backend** (`:8000`, with explicit CORS allowlist & rate limiting), and **Streamlit UI** (`:8501`).

## Future Roadmap (`v2`)

* Switch PDF table extraction to a layout-aware parser (`pdfplumber` / `Docling`) to emit clean Markdown `|` tables and resolve `uni_de_09`.
* Add an optional **local-LLM privacy mode (Ollama)** for zero-cloud inference on sensitive student documents.
* Add a **Regulation Change Detector** to diff admission criteria across semesters (e.g., RWTH `2024/149` vs. `2025/337`).
* Add optional NLI claim-to-evidence verification and expand verified rule sets to additional German CS/AI Master's programmes (TU Munich, KIT, Uni Freiburg).