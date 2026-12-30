# UniAudit DE — German University Admission Pre-Check & Bilingual Regulation RAG (DE / EN)

[![CI](https://github.com/HarshaBalumuri/uniaudit-de/actions/workflows/ci.yml/badge.svg)](https://github.com/HarshaBalumuri/uniaudit-de/actions/workflows/ci.yml) ![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white) ![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B?logo=streamlit&logoColor=white) ![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20DB-DC244C) ![Faithfulness 1.0000](https://img.shields.io/badge/RAGAS%20Faithfulness-1.0000-2ea44f) ![Citation Validity 100%](https://img.shields.io/badge/Citation%20Validity-100%25%20%2856%2F56%29-2ea44f) ![Refusal Accuracy 100%](https://img.shields.io/badge/Trap%20Refusal-100%25%20%286%2F6%29-2ea44f)

**UniAudit DE** is a production-style **Deterministic Admission Pre-Check Auditor + Cross-Lingual German–English RAG Assistant** built for international (especially Indian B.Tech) applicants targeting German Master's programmes (**Saarland University M.Sc. DSAI**, **TU Darmstadt M.Sc. AI & ML**, and **RWTH Aachen M.Sc. Data Science**).

It strictly separates **objective numeric/document verification** (evaluated in pure Python with zero LLM math) from **bilingual regulation Q&A** (grounded in official university PDFs with table-aware chunking, Qdrant metadata filtering, multi-turn follow-up resolution, live `[source, p. X]` verification, and honest refusal).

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

    API["FastAPI Backend (api.py :8000)<br/>CORS Allowlist • Per-IP Rate Limiter • Pydantic Validation"]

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
   * Evaluates objective criteria (IELTS/TOEFL/PTE cutoffs, RWTH GRE percentiles, Saarland's no-MOI rule, APS certificate, referee forms, TU Darmstadt's single-CS-programme rule) in **pure Python**—zero LLM arithmetic.
   * Enforces **4 strict `UNVERIFIED` guardrails**: committee/equivalence reviews, unconverted Indian CGPA/credits, missing student inputs, and criteria absent from the uploaded PDFs **always** return `UNVERIFIED` rather than guessing.
   * Includes a one-click **Download Audit Report (`.md`)** export and an **`Ask Chat →`** bridge button on every `NOT_MET` / `UNVERIFIED` row that jumps straight into the Chat tab with that university's PDF filtered.
2. **Table-Aware Ingestion & 3-Stage Bilingual RAG Pipeline (`DE ↔ EN`):**
   * **Table-Aware PDF Chunking (`ingest.py`, v1.1):** Preserves multi-row admission tables intact up to `1400` chars and automatically re-attaches active section and column headers to continuation chunks if a large table splits.
   * **Qdrant** cosine vector search (`BAAI/bge-m3`) + technical **BM25** lexical search + **Reciprocal Rank Fusion (RRF)** + **`BAAI/bge-reranker-v2-m3`** cross-encoder reranking.
   * Supports **Qdrant + BM25 PDF metadata filtering**, **multi-turn follow-up query resolution**, single-page `[source, p. X]` inline citations, strict reply-language matching, live regex citation verification, and honest refusal on near-miss traps.
3. **Production Hardening, Corpus Hygiene & Automated CI (v1.1):**
   * **API Security (`api.py`):** Environment-configured **CORS allowlist** (`CORS_ORIGINS`, no wildcard default), built-in per-IP sliding-window **rate limiting** (`RATE_LIMIT_PER_MIN`, HTTP `429`), and strict Pydantic schema validation (HTTP `422`).
   * **Corpus Hygiene Auditing:** Excludes superseded Examination Regulations, blank template appendices, outdated portal screenshots (e.g., an outdated 2021 RWTH guide listing IELTS 5.5 vs. GER `2026/085`'s IELTS 6.0), and bundled unrelated degrees (e.g., TU Darmstadt `SB 2023-IV` M.Sc. Mechanics B2/MOI rules).
   * **Automated Testing & CI (`tests/test_core.py`):** 10 fast, zero-GPU `pytest` tests covering boundary values (`IELTS`, `GRE-QR/AW`, referee counts), `UNVERIFIED` guardrails, table-aware header preservation, citation/refusal checks, and FastAPI `TestClient` integration (`200` / `422` / `429`) running automatically on GitHub Actions.

---

## Verified Benchmark Results

### 1. German University Regulations Suite (30 Verified Questions)

Evaluated across **Saarland DSAI**, **TU Darmstadt AI & ML**, and **RWTH Aachen Data Science** (`12 EN→EN`, `12 DE→EN` cross-lingual, `6` near-miss unanswerable traps).

#### Retrieval Ablation (`evaluate_step5.py`)

| Pipeline Stage | Hit@1 | Hit@3 | Hit@5 | MRR@5 | Avg Latency |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Qdrant Dense** (`bge-m3`) | `58.3%` | `87.5%` | `91.7%` | `0.7306` | `3 ms` |
| **2. Qdrant + BM25 (RRF)** | `54.2%` | `91.7%` | `100.0%` | `0.7250` | `3 ms` |
| **3. Hybrid + `bge-reranker-v2-m3`** | **`87.5%`** | **`100.0%`** | **`100.0%`** | **`0.9375`** | `823 ms` *(RTX 4060)* |

* **`+29.2 pp` Hit@1** over dense search (`58.3%` → `87.5%`), **`100.0%` Hit@3**, and **`91.7%` Cross-Lingual `DE → EN` Hit@1** (`11/12` ranked `#1`, zero misses).

#### End-to-End Evaluation (`evaluate_ragas.py` — Deterministic + RAGAS 0.4.3)

| Metric | Score | Details |
| :--- | :---: | :--- |
| **Refusal Accuracy (near-miss traps)** | **`100.0%`** | `6/6` refused honestly (e.g., TU Darmstadt GRE/GATE cutoffs, RWTH APS timing, TU Munich) |
| **Answer Rate (answerable)** | **`95.8%`** | `23/24` answered in `v1.0` (`1` conservative false refusal on split table row `uni_de_09`, addressed in `v1.1`) |
| **Language Match Accuracy** | **`100.0%`** | `30/30` matched query language (`DE` / `EN`) |
| **Citation Page Validity** | **`100.0%`** | **`56/56`** inline `[source, p. X]` tags verified in retrieved context |
| **RAGAS `Faithfulness`** | **`1.0000`** | `23/23` answered questions scored `1.00` (zero hallucinations) |
| **RAGAS `Answer Relevancy` (`bge-m3`)** | **`0.7977`** | `n=24` (`0.8324` across the 23 answered queries) |
| **RAGAS `Context Precision` (no-ref)** | **`0.8217`** | `n=23` (`0.8364` on `DE→EN`, `0.8083` on `EN→EN`) |

---

### 2. Domain Generalization Benchmark — Technical Manuals (52 Questions)

Tested on the exact same pipeline over `BSI TR-02102-1` (99 pp. German) and `FRITZ!Box 7690 Manual` (273 pp. English; 1,134 chunks):

* **Retrieval Ablation:** `Hit@1` improved **`60.0%` → `82.5%`** (`+22.5 pp`), `Hit@5` reached **`97.5%`**, `MRR@5` improved **`0.7225` → `0.8800`**, and `EN → DE` Hit@1 jumped **`50.0%` → `90.0%`**.
* **End-to-End RAGAS (16-Q balanced subset):** `Refusal: 100.0%`, `Language Match: 100.0%`, `Citation Validity: 96.5%`, `Faithfulness: 0.9167`, `Answer Relevancy: 0.9215`.

### Error Analysis & v1.1 Iteration

* **Table chunk boundary split (`uni_de_09` — fixed in v1.1):** In `v1.0`, RWTH's admission table spanned two 800-character chunks on `p. 2`, causing a conservative false refusal on one German B2 query. `v1.1` introduces table-aware chunking (`ingest.py`) that preserves complete table rows and re-attaches column headers across splits.
* **Near-miss trap score overlap:** Because the guides explicitly document *which* rules are missing (e.g., TU Darmstadt GRE thresholds on `p. 4`), the reranker correctly retrieves that page with a high score—making LLM-level grounded refusal essential alongside retrieval.

---

## Quickstart (Local Python)

```powershell
# 1. Create & activate virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure environment variables
Copy-Item .env.example .env
# Edit .env and paste your GEMINI_API_KEY

# 4. Generate verified rule JSONs & build table-aware university vector index
python setup_rules.py
python ingest.py data_uni/ --output chunks_uni.json
python retrieve.py --chunks chunks_uni.json --embeddings embeddings_uni.npy --rebuild --query "test"

# 5. Run offline unit & API integration tests (10 tests)
pytest -v

# 6. Start FastAPI backend (Terminal 1)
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

Starts three healthchecked services: **Qdrant (`v1.12.1`)** (`:6333`), **FastAPI backend** (`:8000`, with explicit CORS & rate limiting), and **Streamlit UI** (`:8501`).

## Future Roadmap (v2)

* Add an optional **local-LLM privacy mode (Ollama)** for zero-cloud inference on sensitive student documents.
* Add a **Regulation Change Detector** to diff admission criteria across semesters (e.g., RWTH `2024/149` vs. `2025/337`).
* Add optional NLI claim-to-evidence verification and expand verified rule sets to additional German CS/AI Master's programmes (TU Munich, KIT, Uni Freiburg).