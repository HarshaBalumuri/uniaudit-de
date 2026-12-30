"""
UniAudit DE — FastAPI Backend for German University Admission Pre-Checks &
Bilingual Regulation Q&A (DE / EN).

v1.1 Hardening:
- Environment-configured CORS allowlist (`CORS_ORIGINS`, no wildcard default).
- Built-in sliding-window per-IP rate limiting (`RATE_LIMIT_PER_MIN`, default 60/min).
- Strict Pydantic input validation without logging sensitive student fields.

Endpoints:
- GET  /health     : Live readiness, CUDA/CPU device, loaded chunks & rule sets
- GET  /sources    : Indexed PDF metadata (for UI corpus panel & source filter)
- GET  /programmes : Loaded deterministic university rule sets
- POST /precheck   : Deterministic Python admission pre-check (zero LLM math)
- POST /ask        : Hybrid RAG Q&A with Qdrant metadata filter, multi-turn
                     follow-up query resolution, and live citation verification
"""

from __future__ import annotations

import asyncio
from collections import Counter, defaultdict, deque
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import os
from pathlib import Path
import re
import sys
import threading
import time
from typing import Any, Literal

# Ensure German umlauts (ä, ö, ü, ß) print cleanly in Windows PowerShell
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

try:
    from dotenv import load_dotenv
    from fastapi import Depends, FastAPI, HTTPException, Request
    from fastapi.middleware.cors import CORSMiddleware
    from google import genai
    from pydantic import BaseModel, Field
except ImportError as exc:
    print(
        f"Error: Missing Step 7 API dependencies ({exc}).\n"
        'Run: pip install fastapi "uvicorn[standard]" streamlit requests',
        file=sys.stderr,
    )
    sys.exit(1)

try:
    from hybrid_retrieve import COLLECTION_NAME, QDRANT_PATH, HybridRetriever
    from rag_answer import (
        DEFAULT_GEMINI_MODEL,
        detect_query_language,
        format_api_error,
        generate_answer,
        load_api_key,
        rewrite_followup_query,
    )
    from retrieve import (
        MODEL_NAME as EMBED_MODEL_NAME,
        build_or_load_embeddings,
        detect_device,
        load_chunks,
        load_embedding_model,
    )
    from rule_checker import load_rule_files, run_all_programmes
except ImportError as exc:
    print(
        f"Error importing project modules ({exc}).\n"
        "Make sure 'api.py' sits in the same folder as retrieve.py, "
        "rag_answer.py, hybrid_retrieve.py, and rule_checker.py.",
        file=sys.stderr,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Security Config (CORS Allowlist + Per-IP Sliding-Window Rate Limiter)
# ---------------------------------------------------------------------------

load_dotenv()

_raw_cors = os.getenv(
    "CORS_ORIGINS",
    "http://localhost:8501,http://127.0.0.1:8501",
)
CORS_ORIGINS: list[str] = [o.strip() for o in _raw_cors.split(",") if o.strip()]

RATE_LIMIT_PER_MIN: int = int(os.getenv("RATE_LIMIT_PER_MIN", "60"))
_RATE_WINDOW_SECONDS: float = 60.0
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)
_rate_lock = threading.Lock()


def reset_rate_limiter() -> None:
    """Clear in-memory rate-limit buckets (used by unit tests)."""
    with _rate_lock:
        _rate_buckets.clear()


def enforce_rate_limit(request: Request) -> None:
    """Reject bursts exceeding `RATE_LIMIT_PER_MIN` requests per client IP."""
    limit = RATE_LIMIT_PER_MIN
    if limit <= 0:
        return
    client_ip = request.client.host if request.client else "unknown"
    now = time.monotonic()
    cutoff = now - _RATE_WINDOW_SECONDS
    with _rate_lock:
        bucket = _rate_buckets[client_ip]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            raise HTTPException(
                status_code=429,
                detail=f"Rate limit exceeded ({limit} requests/minute). Please slow down.",
            )
        bucket.append(now)


# ---------------------------------------------------------------------------
# Constants & Self-Contained Citation / Refusal Checks
# ---------------------------------------------------------------------------

RetrievalMode = Literal["dense", "hybrid", "dense_rerank", "hybrid_rerank"]

_CITATION_RE = re.compile(r"\[([^,\[\]]+\.pdf),\s*p\.\s*(\d+)\]")
_MULTI_CITATION_RE = re.compile(
    r"\[[^\[\]]+\.pdf,\s*p\.\s*\d+\s*,\s*\d+[^\[\]]*\]"
)
_REFUSAL_MARKERS = (
    "could not find the answer",
    "not find the answer to this question",
    "not in the provided documents",
    "provided documents do not contain",
    "do not contain enough information",
    "konnte die antwort",
    "nicht in den bereitgestellten dokumenten",
    "bereitgestellten dokumenten nicht finden",
    "enthalten nicht genügend informationen",
)


def is_refusal(answer: str) -> bool:
    """Return True if the model refused using standard DE/EN refusal phrasing."""
    lowered = answer.lower()
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


def verify_citations(
    answer: str,
    retrieved: list[dict[str, Any]],
) -> dict[str, Any]:
    """Verify every inline `[source, p. X]` tag appeared in retrieved context."""
    allowed = {(c["source"], int(c["page"])) for c in retrieved}
    found = [(src.strip(), int(pg)) for src, pg in _CITATION_RE.findall(answer)]
    multi_bad = _MULTI_CITATION_RE.findall(answer)

    valid_count = sum(1 for pair in found if pair in allowed)
    invalid_refs = [f"{s}:p{p}" for s, p in found if (s, p) not in allowed]

    return {
        "total_citations": len(found),
        "valid_citations": valid_count,
        "invalid_citations": invalid_refs,
        "multi_page_warnings": len(multi_bad),
        "all_valid": (len(found) > 0 and not invalid_refs and not multi_bad),
    }


# ---------------------------------------------------------------------------
# Application State (Loaded Once at Startup)
# ---------------------------------------------------------------------------


@dataclass
class AppState:
    retriever: HybridRetriever | None = None
    genai_client: genai.Client | None = None
    gemini_model: str = DEFAULT_GEMINI_MODEL
    device: str = "cpu"
    total_chunks: int = 0
    sources_info: list[dict[str, Any]] = field(default_factory=list)
    programme_rules: list[dict[str, Any]] = field(default_factory=list)
    reranker_loaded: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


state = AppState()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initialize models, Qdrant, BM25, rule JSONs, and Gemini client once."""
    chunks_path = Path(os.getenv("CHUNKS_PATH", "chunks.json"))
    embeddings_path = Path(os.getenv("EMBEDDINGS_PATH", "embeddings.npy"))
    qdrant_path = Path(os.getenv("QDRANT_PATH", str(QDRANT_PATH)))
    qdrant_url = os.getenv("QDRANT_URL", "").strip() or None
    collection_name = os.getenv("QDRANT_COLLECTION", COLLECTION_NAME)
    preload_reranker = os.getenv("PRELOAD_RERANKER", "1").strip() != "0"

    api_key = load_api_key()
    state.gemini_model = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
    state.device = detect_device()

    print(f"Starting UniAudit DE API on device: {state.device.upper()}...", flush=True)
    chunks = load_chunks(chunks_path)
    embed_model = load_embedding_model(EMBED_MODEL_NAME)
    chunk_embeddings = build_or_load_embeddings(
        chunks=chunks,
        model=embed_model,
        embeddings_path=embeddings_path,
    )

    retriever = HybridRetriever(
        chunks=chunks,
        embeddings=chunk_embeddings,
        embed_model=embed_model,
        qdrant_path=qdrant_path,
        qdrant_url=qdrant_url,
        collection_name=collection_name,
    )
    if preload_reranker:
        retriever.ensure_reranker()
        state.reranker_loaded = True

    counts = Counter(c["source"] for c in chunks)
    max_pages: dict[str, int] = {}
    for c in chunks:
        src = c["source"]
        pg = int(c["page"])
        if pg > max_pages.get(src, 0):
            max_pages[src] = pg

    state.sources_info = [
        {
            "source": src,
            "chunks": counts[src],
            "max_page": max_pages[src],
        }
        for src in sorted(counts)
    ]
    state.total_chunks = len(chunks)
    state.retriever = retriever
    state.genai_client = genai.Client(api_key=api_key)

    rules_dir = Path(os.getenv("RULES_DIR", "rules"))
    try:
        if rules_dir.exists():
            state.programme_rules = load_rule_files(rules_dir)
        else:
            state.programme_rules = load_rule_files(Path("."))
    except FileNotFoundError:
        state.programme_rules = []
        print(
            "[Notice] No '*_rules.json' files found in 'rules/' or '.'. "
            "/precheck will return 503 until rule JSONs are added.",
            flush=True,
        )

    print(
        f"UniAudit DE API ready! {state.total_chunks} chunks | {len(state.sources_info)} PDFs | "
        f"{len(state.programme_rules)} rule sets | CORS={CORS_ORIGINS} | "
        f"RateLimit={RATE_LIMIT_PER_MIN}/min | Gemini={state.gemini_model}",
        flush=True,
    )

    try:
        yield
    finally:
        print("Shutting down UniAudit DE API (closing Qdrant & Gemini client)...", flush=True)
        if state.retriever is not None:
            state.retriever.close()
        if state.genai_client is not None:
            try:
                state.genai_client.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# FastAPI App & Pydantic Schemas
# ---------------------------------------------------------------------------

app = FastAPI(
    title="UniAudit DE — Admission Pre-Check & Bilingual RAG API",
    description=(
        "Deterministic admission pre-checks + cross-lingual DE/EN regulation Q&A "
        "powered by BAAI/bge-m3, Qdrant, BM25 (RRF), BAAI/bge-reranker-v2-m3, and Gemini."
    ),
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "Authorization"],
)


class ChatTurn(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(..., max_length=2000)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=2000)
    mode: RetrievalMode = Field(default="hybrid_rerank")
    top_k: int = Field(default=7, ge=1, le=15)
    candidate_k: int = Field(default=25, ge=5, le=50)
    rerank_k: int = Field(default=25, ge=5, le=50)
    source_filter: str | None = Field(default=None)
    history: list[ChatTurn] = Field(default_factory=list)


class SourceChunk(BaseModel):
    rank: int
    score: float
    chunk_id: str
    source: str
    page: int
    text: str
    dense_rank: int | None = None
    dense_score: float | None = None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    rrf_score: float | None = None
    rerank_score: float | None = None


class CitationCheck(BaseModel):
    total_citations: int
    valid_citations: int
    invalid_citations: list[str]
    multi_page_warnings: int
    all_valid: bool


class TimingInfo(BaseModel):
    retrieve_ms: float
    generate_s: float
    total_s: float


class UsageInfo(BaseModel):
    prompt_tokens: int
    output_tokens: int


class PrecheckRequest(BaseModel):
    """Unified student profile for deterministic multi-university pre-checks."""

    degree_country: str = Field(default="India", max_length=100)
    citizenship_eu_eea: bool = Field(default=False)
    is_bildungsinlaender: bool = Field(default=False)
    degree_from_ehea_ch_uk: bool = Field(default=False)
    gpa_and_class_rank: float | None = Field(default=None, ge=0.0, le=100.0)
    gpa_and_class_rank_converted: bool = Field(default=False)
    ielts_score: float | None = Field(default=None, ge=0.0, le=9.0)
    toefl_ibt_score: float | None = Field(default=None, ge=0.0, le=120.0)
    toefl_2026_scale: float | None = Field(default=None, ge=0.0, le=6.0)
    pte_score: float | None = Field(default=None, ge=0.0, le=90.0)
    english_moi_only: bool = Field(default=False)
    english_exempt_country_degree: bool = Field(default=False)
    english_bachelor_thesis: bool = Field(default=False)
    gre_general_taken: bool | None = Field(default=None)
    gre_quant_percentile: float | None = Field(default=None, ge=0.0, le=100.0)
    gre_verbal_percentile: float | None = Field(default=None, ge=0.0, le=100.0)
    gre_aw_score: float | None = Field(default=None, ge=0.0, le=6.0)
    gate_india_taken: bool | None = Field(default=None)
    has_aps_certificate: bool | None = Field(default=None)
    recommendation_forms_count: int | None = Field(default=None, ge=0, le=10)
    single_cs_application_acknowledged: bool | None = Field(default=None)


class AskResponse(BaseModel):
    question: str
    effective_query: str
    source_filter: str | None = None
    answer: str
    language: str
    mode: RetrievalMode
    model: str
    refused: bool
    citation_check: CitationCheck
    sources: list[SourceChunk]
    timing: TimingInfo
    usage: UsageInfo | None = None


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@app.get("/health")
def health_check() -> dict[str, Any]:
    """Return live backend readiness, hardware device, and loaded components."""
    ready = state.retriever is not None and state.genai_client is not None
    return {
        "status": "ok" if ready else "loading",
        "device": state.device,
        "embed_model": EMBED_MODEL_NAME,
        "reranker_model": (
            state.retriever.reranker_model_name if state.retriever is not None else None
        ),
        "reranker_loaded": state.reranker_loaded,
        "gemini_model": state.gemini_model,
        "total_chunks": state.total_chunks,
        "sources_count": len(state.sources_info),
        "programmes_loaded": len(state.programme_rules),
        "available_modes": ["hybrid_rerank", "hybrid", "dense_rerank", "dense"],
    }


@app.get("/programmes")
def list_programmes() -> dict[str, Any]:
    """Return metadata for all loaded deterministic admission rule sets."""
    return {
        "count": len(state.programme_rules),
        "programmes": [
            {
                "programme_id": r["programme_id"],
                "programme_name": r["programme_name"],
                "source_pdf": r["source_pdf"],
                "document_date": r.get("document_date", "unknown"),
                "criteria_count": len(r.get("criteria", [])),
            }
            for r in state.programme_rules
        ],
    }


@app.post("/precheck", dependencies=[Depends(enforce_rate_limit)])
def run_admission_precheck(payload: PrecheckRequest) -> dict[str, Any]:
    """Run deterministic Python admission pre-checks across all loaded universities."""
    if not state.programme_rules:
        raise HTTPException(
            status_code=503,
            detail="No '*_rules.json' files are loaded. Place rule JSONs in 'rules/' and restart.",
        )

    profile = payload.model_dump()
    reports = run_all_programmes(state.programme_rules, profile)
    return {
        "disclaimer": (
            "Informational pre-check only — NOT an official admission decision. "
            "Committee reviews, foreign degree equivalence, and unconverted Indian "
            "CGPA/credits intentionally remain UNVERIFIED."
        ),
        "programmes_checked": len(reports),
        "reports": [rep.to_dict() for rep in reports],
    }


@app.get("/sources")
def list_sources() -> dict[str, Any]:
    """Return indexed PDF filenames, chunk counts, and highest page numbers."""
    return {
        "total_chunks": state.total_chunks,
        "sources": state.sources_info,
    }


@app.post("/ask", response_model=AskResponse, dependencies=[Depends(enforce_rate_limit)])
async def ask_question(payload: AskRequest) -> AskResponse:
    """Resolve optional follow-ups, retrieve chunks (with optional filter), generate & verify."""
    if state.retriever is None or state.genai_client is None:
        raise HTTPException(status_code=503, detail="Backend is still initializing.")

    question = payload.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    source_filter = (payload.source_filter or "").strip() or None
    if source_filter is not None:
        known_sources = {s["source"] for s in state.sources_info}
        if source_filter not in known_sources:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown source_filter '{source_filter}'. Available: {sorted(known_sources)}",
            )

    total_t0 = time.perf_counter()

    # Step 1: Resolve conversational follow-up into a standalone query when history exists
    effective_query = question
    if payload.history:
        history_dicts = [t.model_dump() for t in payload.history]
        effective_query = await asyncio.to_thread(
            rewrite_followup_query,
            state.genai_client,
            state.gemini_model,
            question,
            history_dicts,
        )

    reply_lang = detect_query_language(effective_query) or detect_query_language(question) or "auto"

    # Step 2: Retrieve relevant chunks (respecting optional Qdrant + BM25 source filter)
    def _retrieve_sync() -> list[dict[str, Any]]:
        assert state.retriever is not None
        with state.lock:
            if "rerank" in payload.mode and not state.reranker_loaded:
                state.retriever.ensure_reranker()
                state.reranker_loaded = True
            return state.retriever.retrieve(
                query=effective_query,
                top_k=payload.top_k,
                mode=payload.mode,
                candidate_k=max(payload.candidate_k, payload.top_k),
                rerank_k=max(payload.rerank_k, payload.top_k),
                source_filter=source_filter,
            )

    t_ret0 = time.perf_counter()
    results = await asyncio.to_thread(_retrieve_sync)
    retrieve_ms = (time.perf_counter() - t_ret0) * 1000

    # Step 3: Generate strictly grounded cited answer
    def _generate_sync() -> tuple[str, dict[str, int] | None]:
        assert state.genai_client is not None
        return generate_answer(
            client=state.genai_client,
            gemini_model=state.gemini_model,
            query=effective_query,
            results=results,
        )

    t_gen0 = time.perf_counter()
    try:
        answer, usage = await asyncio.to_thread(_generate_sync)
    except Exception as exc:
        friendly = format_api_error(exc, state.gemini_model)
        msg = str(exc)
        if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
            raise HTTPException(status_code=429, detail=friendly) from exc
        if any(k in msg for k in ("403", "404", "PERMISSION_DENIED", "API_KEY_INVALID", "NOT_FOUND")):
            raise HTTPException(status_code=502, detail=friendly) from exc
        raise HTTPException(status_code=500, detail=friendly) from exc

    generate_s = time.perf_counter() - t_gen0
    total_s = time.perf_counter() - total_t0

    refused = is_refusal(answer)
    cite_info = verify_citations(answer, results)

    source_chunks = [
        SourceChunk(
            rank=int(r["rank"]),
            score=round(float(r["score"]), 4),
            chunk_id=str(r["chunk_id"]),
            source=str(r["source"]),
            page=int(r["page"]),
            text=str(r["text"]),
            dense_rank=r.get("dense_rank"),
            dense_score=round(float(r["dense_score"]), 4)
            if r.get("dense_score") is not None
            else None,
            bm25_rank=r.get("bm25_rank"),
            bm25_score=round(float(r["bm25_score"]), 2)
            if r.get("bm25_score") is not None
            else None,
            rrf_score=round(float(r["rrf_score"]), 4)
            if r.get("rrf_score") is not None
            else None,
            rerank_score=round(float(r["rerank_score"]), 4)
            if r.get("rerank_score") is not None
            else None,
        )
        for r in results
    ]

    return AskResponse(
        question=question,
        effective_query=effective_query,
        source_filter=source_filter,
        answer=answer,
        language=reply_lang,
        mode=payload.mode,
        model=state.gemini_model,
        refused=refused,
        citation_check=CitationCheck(**cite_info),
        sources=source_chunks,
        timing=TimingInfo(
            retrieve_ms=round(retrieve_ms, 1),
            generate_s=round(generate_s, 2),
            total_s=round(total_s, 2),
        ),
        usage=UsageInfo(**usage) if usage else None,
    )


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("API_HOST", "127.0.0.1")
    port = int(os.getenv("API_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)