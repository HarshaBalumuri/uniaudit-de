"""
Step 6: Automated End-to-End RAG Evaluation (RAGAS 0.4 + Grounding Checks).

This script evaluates your full pipeline (Retrieval + Generation together):
  Phase 1  : Runs your Step 5 retriever (`hybrid_retrieve.py`) + Step 4 Gemini
             generator (`rag_answer.py`) and caches answers to disk so you
             never waste API calls if a rate limit interrupts judging.
  Phase 2a : Runs 3 instant deterministic checks (0 API calls):
               - Refusal Accuracy   (unanswerable questions & near-miss traps)
               - Language Match     (DE question -> DE reply, EN -> EN)
               - Citation Validity  (every `[source, p. X]` exists in context!)
  Phase 2b : Runs 3 reference-free RAGAS 0.4.3 LLM-as-a-Judge metrics on
             answerable questions using Gemini (OpenAI-compatible endpoint) +
             your local `BAAI/bge-m3` model (zero paid embedding calls!):
               - Faithfulness                    (grounded vs. hallucinated)
               - AnswerRelevancy                 (actually answers the question)
               - ContextPrecisionWithoutReference (useful chunks ranked first)

Usage:
    # Fast smoke check FIRST (Phase 1 + deterministic checks only, no ragas needed):
    python evaluate_ragas.py --skip-ragas

    # Default balanced RAGAS run (12 answerables + 4 hard traps = 16 questions):
    python evaluate_ragas.py

    # Compare Step 4 Dense vs Step 5 Hybrid+Rerank end-to-end:
    python evaluate_ragas.py --mode dense --output step6_dense_ragas.json

    # Full 52-question run (takes longer on Gemini free tier due to judge calls):
    python evaluate_ragas.py --all --delay 4.0
"""

from __future__ import annotations

import argparse
import asyncio
from collections import defaultdict
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

# Disable anonymous RAGAS telemetry before importing ragas
os.environ.setdefault("RAGAS_DO_NOT_TRACK", "true")

# Ensure German umlauts (ä, ö, ü, ß) print cleanly in Windows PowerShell
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

try:
    from dotenv import load_dotenv
    from google import genai
except ImportError as exc:
    print(
        f"Error: Missing Step 4 dependencies ({exc}).\n"
        "Run: pip install google-genai python-dotenv",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    from evaluate_retrieval import load_and_validate_dataset, safe_mean
    from hybrid_retrieve import COLLECTION_NAME, QDRANT_PATH, HybridRetriever
    from rag_answer import (
        DEFAULT_GEMINI_MODEL,
        detect_query_language,
        format_api_error,
        generate_answer,
        load_api_key,
    )
    from retrieve import (
        MODEL_NAME as EMBED_MODEL_NAME,
        build_or_load_embeddings,
        load_chunks,
        load_embedding_model,
    )
except ImportError as exc:
    print(
        f"Error importing project modules ({exc}).\n"
        "Make sure 'evaluate_ragas.py' sits in the same folder as retrieve.py, "
        "rag_answer.py, hybrid_retrieve.py, and evaluate_retrieval.py.",
        file=sys.stderr,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Constants & Regex Helpers
# ---------------------------------------------------------------------------

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

# Matches valid single-page citations: [bsi_tr02102_1_de.pdf, p. 51]
_CITATION_RE = re.compile(r"\[([^,\[\]]+\.pdf),\s*p\.\s*(\d+)\]")

# Detects malformed combined citations: [file.pdf, p. 229, 216]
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

# Default hard unanswerables used in balanced subset mode
_HARD_TRAP_IDS = ("unans_en_06", "unans_de_06", "unans_en_01", "unans_de_01")


# ---------------------------------------------------------------------------
# 1. Deterministic Quality Checks (0 API Calls!)
# ---------------------------------------------------------------------------


def is_refusal(answer: str) -> bool:
    """Return True if the model refused to answer using standard refusal phrasing."""
    lowered = answer.lower()
    return any(marker in lowered for marker in _REFUSAL_MARKERS)


def strip_citations(answer: str) -> str:
    """
    Remove inline `[source, p. X]` tags before passing `response` to RAGAS.

    Why? Chunk body text doesn't contain filenames like `bsi_tr02102_1_de.pdf`,
    so leaving citation brackets in can trick Faithfulness into treating source
    tags as unsupported claims. (We validate citations separately!)
    """
    cleaned = _CITATION_RE.sub("", answer)
    cleaned = _MULTI_CITATION_RE.sub("", cleaned)
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    return cleaned.strip()


def check_citations(
    answer: str,
    retrieved_contexts: list[dict[str, Any]],
) -> dict[str, Any]:
    """
    Verify every inline `[source, p. X]` tag in `answer` actually appeared in
    the retrieved chunks sent to Gemini (catches hallucinated page numbers!).
    """
    allowed = {(c["source"], int(c["page"])) for c in retrieved_contexts}
    found = [
        (src.strip(), int(pg)) for src, pg in _CITATION_RE.findall(answer)
    ]
    multi_bad = _MULTI_CITATION_RE.findall(answer)

    valid_count = sum(1 for pair in found if pair in allowed)
    invalid_refs = [f"{s}:p{p}" for s, p in found if (s, p) not in allowed]

    return {
        "total_citations": len(found),
        "valid_citations": valid_count,
        "invalid_citations": invalid_refs,
        "multi_page_bracket_warnings": len(multi_bad),
        "has_citation": len(found) > 0,
        "all_valid": (len(found) > 0 and not invalid_refs and not multi_bad),
    }


def check_language_match(expected_lang: str, answer: str) -> bool | None:
    """Check if the reply language matches the question language ('de' / 'en')."""
    detected = detect_query_language(answer)
    if detected is None:
        return None
    return detected == expected_lang


def _is_valid_score(val: Any) -> bool:
    return isinstance(val, (int, float)) and not math.isnan(float(val))


# ---------------------------------------------------------------------------
# 2. Balanced Subset Selection & Disk Checkpointing
# ---------------------------------------------------------------------------


def select_eval_subset(
    dataset: list[dict[str, Any]],
    run_all: bool,
    per_cat: int,
) -> list[dict[str, Any]]:
    """Select either all 52 questions or a balanced, rate-limit-friendly subset."""
    if run_all:
        return list(dataset)

    ans_cats = (
        "de_to_de",
        "en_to_en",
        "cross_lingual_en_de",
        "cross_lingual_de_en",
    )
    selected: list[dict[str, Any]] = []

    for cat in ans_cats:
        items = [d for d in dataset if d["category"] == cat]
        selected.extend(items[: max(per_cat, 1)])

    # Always include our toughest near-miss traps first
    unans_all = [d for d in dataset if d["category"] == "unanswerable"]
    by_id = {d["id"]: d for d in unans_all}
    traps = [by_id[qid] for qid in _HARD_TRAP_IDS if qid in by_id]
    if len(traps) < 4:
        used = {t["id"] for t in traps}
        traps.extend(d for d in unans_all if d["id"] not in used)
    selected.extend(traps[: max(4, per_cat)])

    return selected


def load_json_dict(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_json(path: Path, payload: Any) -> None:
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


# ---------------------------------------------------------------------------
# 3. Retry Helper for Gemini Free-Tier Rate Limits
# ---------------------------------------------------------------------------


def _is_retryable_error(exc: Exception) -> bool:
    msg = str(exc).lower()
    markers = (
        "429",
        "resource_exhausted",
        "rate limit",
        "ratelimit",
        "quota",
        "503",
        "502",
        "500",
        "timeout",
        "overloaded",
        "unavailable",
    )
    return any(m in msg for m in markers)


async def retry_async(coro_factory: Any, label: str, max_retries: int = 4, base_wait: float = 15.0) -> Any:
    """Retry async judge calls with exponential backoff on HTTP 429 / transient errors."""
    for attempt in range(max_retries + 1):
        try:
            return await coro_factory()
        except Exception as exc:
            if attempt >= max_retries or not _is_retryable_error(exc):
                raise
            wait_s = base_wait * (2 ** attempt)
            print(
                f"    [Retry {attempt + 1}/{max_retries}] {label}: "
                f"rate-limit/transient error — sleeping {wait_s:.0f}s...",
                flush=True,
            )
            await asyncio.sleep(wait_s)


# ---------------------------------------------------------------------------
# 4. Phase 1: Retrieve + Generate (Cached to Disk)
# ---------------------------------------------------------------------------


def run_generation_phase(
    subset: list[dict[str, Any]],
    mode: str,
    top_k: int,
    candidate_k: int,
    rerank_k: int,
    chunks: list[dict[str, Any]],
    chunk_embeddings: Any,
    embed_model: Any,
    qdrant_path: Path,
    gemini_model: str,
    api_key: str,
    cache_path: Path,
    rebuild_answers: bool,
    delay_s: float,
) -> list[dict[str, Any]]:
    """Run retrieval + Gemini generation for every question (with JSON cache)."""
    cache = {} if rebuild_answers else load_json_dict(cache_path)
    missing = [d for d in subset if f"{mode}__{d['id']}" not in cache]

    if missing:
        print(
            f"\nPhase 1: Running '{mode}' retrieval + Gemini generation "
            f"for {len(missing)} uncached question(s)...",
            flush=True,
        )

        # Retrieve contexts for all uncached questions first, then close Qdrant lock cleanly
        retrieved_map: dict[str, list[dict[str, Any]]] = {}
        with HybridRetriever(
            chunks=chunks,
            embeddings=chunk_embeddings,
            embed_model=embed_model,
            qdrant_path=qdrant_path,
            collection_name=COLLECTION_NAME,
        ) as retriever:
            if "rerank" in mode:
                retriever.ensure_reranker()

            for idx, entry in enumerate(missing, start=1):
                t0 = time.perf_counter()
                res = retriever.retrieve(
                    query=entry["question"],
                    top_k=top_k,
                    mode=mode,
                    candidate_k=candidate_k,
                    rerank_k=rerank_k,
                )
                ms = (time.perf_counter() - t0) * 1000
                retrieved_map[entry["id"]] = res
                print(
                    f"  [Retrieve {idx:>2}/{len(missing)}] {entry['id']:<13} "
                    f"({ms:>5.0f} ms) top={res[0]['source']}:p{res[0]['page']}"
                    if res
                    else f"  [Retrieve {idx:>2}/{len(missing)}] {entry['id']:<13} (no hits)",
                    flush=True,
                )

        # Generate grounded cited answers with Gemini API
        with genai.Client(api_key=api_key) as client:
            for idx, entry in enumerate(missing, start=1):
                results = retrieved_map[entry["id"]]
                answer = ""
                usage = None
                gen_s = 0.0

                for attempt in range(5):
                    t1 = time.perf_counter()
                    try:
                        answer, usage = generate_answer(
                            client=client,
                            gemini_model=gemini_model,
                            query=entry["question"],
                            results=results,
                        )
                        gen_s = time.perf_counter() - t1
                        break
                    except Exception as exc:
                        if attempt < 4 and _is_retryable_error(exc):
                            wait_s = 15.0 * (2 ** attempt)
                            print(
                                f"    [Retry {attempt + 1}/4] {entry['id']}: "
                                f"{format_api_error(exc, gemini_model)} — waiting {wait_s:.0f}s...",
                                flush=True,
                            )
                            time.sleep(wait_s)
                        else:
                            raise RuntimeError(
                                f"Failed generating answer for '{entry['id']}': "
                                f"{format_api_error(exc, gemini_model)}"
                            ) from exc

                cache_key = f"{mode}__{entry['id']}"
                cache[cache_key] = {
                    "id": entry["id"],
                    "mode": mode,
                    "model": gemini_model,
                    "question": entry["question"],
                    "language": entry["language"],
                    "category": entry["category"],
                    "answerable": entry["answerable"],
                    "expected_source": entry.get("expected_source"),
                    "expected_pages": entry.get("expected_pages"),
                    "answer": answer,
                    "usage": usage,
                    "generation_s": round(gen_s, 2),
                    "retrieved": [
                        {
                            "rank": int(r["rank"]),
                            "score": round(float(r["score"]), 4),
                            "source": r["source"],
                            "page": int(r["page"]),
                            "chunk_id": r["chunk_id"],
                            "text": r["text"],
                        }
                        for r in results
                    ],
                }
                # Checkpoint after every single answer
                save_json(cache_path, cache)
                tag = "REFUSED" if is_refusal(answer) else "ANSWERED"
                print(
                    f"  [Generate {idx:>2}/{len(missing)}] {entry['id']:<13} "
                    f"({gen_s:.2f}s | {tag})",
                    flush=True,
                )

                if idx < len(missing) and delay_s > 0:
                    time.sleep(delay_s)
    else:
        print(
            f"\nPhase 1: Loaded all {len(subset)} cached '{mode}' answers from "
            f"'{cache_path}'. (Pass --rebuild-answers to regenerate.)"
        )

    return [cache[f"{mode}__{d['id']}"] for d in subset]


# ---------------------------------------------------------------------------
# 5. Phase 2a: Deterministic Checks (Refusal, Language, Citations)
# ---------------------------------------------------------------------------


def evaluate_deterministic(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute zero-API-call RAG contract metrics on every record."""
    unans_correct = 0
    unans_total = 0
    ans_answered = 0
    ans_total = 0
    lang_ok = 0
    lang_total = 0
    cite_all_valid = 0
    cite_has_any = 0
    cite_total_tags = 0
    cite_valid_tags = 0

    for rec in records:
        refused = is_refusal(rec["answer"])
        lang_match = check_language_match(rec["language"], rec["answer"])
        cite_info = check_citations(rec["answer"], rec["retrieved"])

        rec["deterministic"] = {
            "refused": refused,
            "language_match": lang_match,
            **cite_info,
        }

        if lang_match is not None:
            lang_total += 1
            if lang_match:
                lang_ok += 1

        if rec["answerable"]:
            ans_total += 1
            if not refused:
                ans_answered += 1
                if cite_info["has_citation"]:
                    cite_has_any += 1
                if cite_info["all_valid"]:
                    cite_all_valid += 1
                cite_total_tags += cite_info["total_citations"]
                cite_valid_tags += cite_info["valid_citations"]
        else:
            unans_total += 1
            if refused:
                unans_correct += 1

    return {
        "refusal_accuracy": round(unans_correct / unans_total, 4) if unans_total else None,
        "unans_refused_count": unans_correct,
        "unans_total": unans_total,
        "answer_rate": round(ans_answered / ans_total, 4) if ans_total else None,
        "ans_answered_count": ans_answered,
        "ans_total": ans_total,
        "language_match_accuracy": round(lang_ok / lang_total, 4) if lang_total else None,
        "lang_ok_count": lang_ok,
        "lang_total": lang_total,
        "citation_presence_rate": (
            round(cite_has_any / ans_answered, 4) if ans_answered else None
        ),
        "citation_validity_rate": (
            round(cite_valid_tags / cite_total_tags, 4) if cite_total_tags else None
        ),
        "citation_all_valid_answers": cite_all_valid,
        "valid_citation_tags": cite_valid_tags,
        "total_citation_tags": cite_total_tags,
    }


# ---------------------------------------------------------------------------
# 6. Phase 2b: RAGAS 0.4.3 LLM-as-a-Judge Evaluation
# ---------------------------------------------------------------------------


async def run_ragas_scoring(
    records: list[dict[str, Any]],
    embed_model: Any,
    api_key: str,
    judge_model: str,
    strictness: int,
    delay_s: float,
    output_path: Path,
    progress_payload_builder: Any,
) -> dict[str, Any]:
    """
    Score answerable questions using RAGAS 0.4.3 collections API:
      - Faithfulness
      - AnswerRelevancy (backed by your local multilingual `bge-m3` embeddings!)
      - ContextPrecisionWithoutReference
    """
    try:
        from openai import AsyncOpenAI
        from ragas.llms import llm_factory
        from ragas.metrics.collections import (
            AnswerRelevancy,
            ContextPrecisionWithoutReference,
            Faithfulness,
        )
        try:
            from ragas.embeddings.base import BaseRagasEmbedding
        except ImportError:
            from ragas.embeddings import BaseRagasEmbedding  # type: ignore[no-redef]
    except ImportError as exc:
        raise RuntimeError(
            f"RAGAS dependencies are missing ({exc}).\n"
            'Install them with:\n    pip install "ragas==0.4.3" "langchain-community<0.4" openai'
        ) from exc

    class LocalBgeM3RagasEmbedding(BaseRagasEmbedding):
        """Adapts your already-loaded local `BAAI/bge-m3` model to RAGAS 0.4."""

        def __init__(self, model: Any) -> None:
            super().__init__()
            self._model = model

        def embed_text(self, text: str, **kwargs: Any) -> list[float]:
            vec = self._model.encode(
                text, normalize_embeddings=True, convert_to_numpy=True
            )
            return vec.tolist()

        async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:
            return await asyncio.to_thread(self.embed_text, text, **kwargs)

        def embed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            if not texts:
                return []
            vecs = self._model.encode(
                texts, normalize_embeddings=True, convert_to_numpy=True
            )
            return vecs.tolist()

        async def aembed_texts(self, texts: list[str], **kwargs: Any) -> list[list[float]]:
            return await asyncio.to_thread(self.embed_texts, texts, **kwargs)

    answerable = [r for r in records if r["answerable"]]
    print(
        f"\nPhase 2b: Scoring {len(answerable)} answerable question(s) with RAGAS 0.4.3 "
        f"(judge='{judge_model}', strictness={strictness}, delay={delay_s}s)...\n"
        "(Note: Each question triggers ~6-10 judge calls; automatic backoff handles 429s.)",
        flush=True,
    )

    client = AsyncOpenAI(
        api_key=api_key,
        base_url=GEMINI_OPENAI_BASE_URL,
    )

    try:
        try:
            judge_llm = llm_factory(
                judge_model,
                provider="openai",
                client=client,
                temperature=0.0,
                max_tokens=4096,
            )
        except TypeError:
            judge_llm = llm_factory(judge_model, provider="openai", client=client)

        ragas_embeddings = LocalBgeM3RagasEmbedding(embed_model)

        faith_metric = Faithfulness(llm=judge_llm)
        relev_metric = AnswerRelevancy(
            llm=judge_llm,
            embeddings=ragas_embeddings,
            strictness=strictness,
        )
        cprec_metric = ContextPrecisionWithoutReference(llm=judge_llm)

        for idx, rec in enumerate(answerable, start=1):
            contexts = [c["text"] for c in rec["retrieved"]]
            clean_resp = strip_citations(rec["answer"])
            question = rec["question"]
            scores: dict[str, float | None] = {
                "faithfulness": None,
                "answer_relevancy": None,
                "context_precision": None,
            }

            if rec["deterministic"]["refused"]:
                # On an honest refusal for an answerable Q, relevancy is 0.0;
                # skip Faithfulness/ContextPrecision LLM calls so NaN won't skew means.
                scores["answer_relevancy"] = 0.0
                rec["ragas"] = {**scores, "note": "skipped_judge_due_to_refusal"}
                print(
                    f"  [RAGAS {idx:>2}/{len(answerable)}] {rec['id']:<13} "
                    f"REFUSED (relevancy=0.00)",
                    flush=True,
                )
                continue

            # 1) Faithfulness
            try:
                res_f = await retry_async(
                    lambda: faith_metric.ascore(
                        user_input=question,
                        response=clean_resp,
                        retrieved_contexts=contexts,
                    ),
                    label=f"{rec['id']} faithfulness",
                )
                val_f = float(res_f.value)
                scores["faithfulness"] = round(val_f, 4) if not math.isnan(val_f) else None
            except Exception as exc:
                print(f"    [Warn] {rec['id']} faithfulness failed: {exc}", flush=True)

            if delay_s > 0:
                await asyncio.sleep(delay_s)

            # 2) AnswerRelevancy (uses local bge-m3!)
            try:
                res_r = await retry_async(
                    lambda: relev_metric.ascore(
                        user_input=question,
                        response=clean_resp,
                    ),
                    label=f"{rec['id']} answer_relevancy",
                )
                val_r = float(res_r.value)
                scores["answer_relevancy"] = round(val_r, 4) if not math.isnan(val_r) else None
            except Exception as exc:
                print(f"    [Warn] {rec['id']} answer_relevancy failed: {exc}", flush=True)

            if delay_s > 0:
                await asyncio.sleep(delay_s)

            # 3) ContextPrecisionWithoutReference
            try:
                res_c = await retry_async(
                    lambda: cprec_metric.ascore(
                        user_input=question,
                        response=clean_resp,
                        retrieved_contexts=contexts,
                    ),
                    label=f"{rec['id']} context_precision",
                )
                val_c = float(res_c.value)
                scores["context_precision"] = round(val_c, 4) if not math.isnan(val_c) else None
            except Exception as exc:
                print(f"    [Warn] {rec['id']} context_precision failed: {exc}", flush=True)

            rec["ragas"] = scores
            f_s = f"{scores['faithfulness']:.2f}" if scores["faithfulness"] is not None else "n/a"
            r_s = f"{scores['answer_relevancy']:.2f}" if scores["answer_relevancy"] is not None else "n/a"
            c_s = f"{scores['context_precision']:.2f}" if scores["context_precision"] is not None else "n/a"
            print(
                f"  [RAGAS {idx:>2}/{len(answerable)}] {rec['id']:<13}  "
                f"Faith: {f_s}  |  Relev: {r_s}  |  CtxPrec: {c_s}",
                flush=True,
            )

            # Checkpoint report incrementally so partial runs are never lost
            save_json(output_path, progress_payload_builder(partial=True))

            if idx < len(answerable) and delay_s > 0:
                await asyncio.sleep(delay_s)
    finally:
        await client.close()

    return aggregate_ragas(answerable)


def aggregate_ragas(answerable: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate RAGAS scores overall and per question category."""
    metric_keys = ("faithfulness", "answer_relevancy", "context_precision")
    overall: dict[str, Any] = {}
    for key in metric_keys:
        vals = [
            float(r["ragas"][key])
            for r in answerable
            if r.get("ragas") and _is_valid_score(r["ragas"].get(key))
        ]
        overall[key] = round(safe_mean(vals), 4) if vals else None
        overall[f"{key}_n"] = len(vals)

    by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in answerable:
        by_cat[r["category"]].append(r)

    per_category: dict[str, dict[str, float | None]] = {}
    for cat, items in sorted(by_cat.items()):
        cat_stats: dict[str, float | None] = {}
        for key in metric_keys:
            vals = [
                float(x["ragas"][key])
                for x in items
                if x.get("ragas") and _is_valid_score(x["ragas"].get(key))
            ]
            cat_stats[key] = round(safe_mean(vals), 4) if vals else None
        per_category[cat] = cat_stats

    return {"overall": overall, "per_category": per_category}


# ---------------------------------------------------------------------------
# 7. Reporting
# ---------------------------------------------------------------------------


def _fmt_pct(val: float | None) -> str:
    return f"{val * 100:.1f}%" if val is not None else "n/a"


def _fmt_score(val: float | None) -> str:
    return f"{val:.4f}" if val is not None else "n/a"


def print_summary_report(
    mode: str,
    records: list[dict[str, Any]],
    det: dict[str, Any],
    ragas_summary: dict[str, Any] | None,
) -> None:
    """Print an easy-to-read Step 6 report ready for your README."""
    print("\n" + "=" * 78)
    print(f"STEP 6 END-TO-END RAG EVALUATION REPORT  |  mode={mode}")
    print("=" * 78)
    print(
        f"Evaluated: {len(records)} questions "
        f"({det['ans_total']} answerable, {det['unans_total']} unanswerable)"
    )

    print("\n--- Deterministic Contract Checks (0 Judge Calls) ---")
    print(
        f"  Refusal Accuracy (traps)   : {_fmt_pct(det['refusal_accuracy'])}  "
        f"({det['unans_refused_count']}/{det['unans_total']} refused)"
    )
    print(
        f"  Answer Rate (answerable)   : {_fmt_pct(det['answer_rate'])}  "
        f"({det['ans_answered_count']}/{det['ans_total']} answered)"
    )
    print(
        f"  Language Match Accuracy    : {_fmt_pct(det['language_match_accuracy'])}  "
        f"({det['lang_ok_count']}/{det['lang_total']})"
    )
    print(
        f"  Citation Presence Rate     : {_fmt_pct(det['citation_presence_rate'])}  "
        f"(answers containing >=1 [source, p. X])"
    )
    print(
        f"  Citation Page Validity     : {_fmt_pct(det['citation_validity_rate'])}  "
        f"({det['valid_citation_tags']}/{det['total_citation_tags']} cited tags verified in context)"
    )

    if ragas_summary:
        ov = ragas_summary["overall"]
        print("\n--- RAGAS 0.4.3 Metrics (Answerable Questions, 0.00 - 1.00) ---")
        print(
            f"  Faithfulness               : {_fmt_score(ov['faithfulness'])}  "
            f"(n={ov['faithfulness_n']})"
        )
        print(
            f"  Answer Relevancy (bge-m3)  : {_fmt_score(ov['answer_relevancy'])}  "
            f"(n={ov['answer_relevancy_n']})"
        )
        print(
            f"  Context Precision (no-ref) : {_fmt_score(ov['context_precision'])}  "
            f"(n={ov['context_precision_n']})"
        )

        print("\n--- RAGAS Breakdown by Category ---")
        print(f"  {'Category':<24} {'Faithful':>10} {'Relevancy':>10} {'CtxPrec':>10}")
        print("  " + "-" * 56)
        for cat, st in ragas_summary["per_category"].items():
            print(
                f"  {cat:<24} "
                f"{_fmt_score(st['faithfulness']):>10} "
                f"{_fmt_score(st['answer_relevancy']):>10} "
                f"{_fmt_score(st['context_precision']):>10}"
            )

    # Highlight any issues or lowest-scoring samples to inspect manually
    flagged: list[str] = []
    for rec in records:
        d = rec["deterministic"]
        issues: list[str] = []
        if not rec["answerable"] and not d["refused"]:
            issues.append("HALLUCINATED_ON_UNANSWERABLE")
        if rec["answerable"] and d["refused"]:
            issues.append("FALSE_REFUSAL")
        if d["language_match"] is False:
            issues.append(f"WRONG_LANG(expected={rec['language']})")
        if d["invalid_citations"]:
            issues.append(f"INVALID_CITES={d['invalid_citations']}")
        if d["multi_page_bracket_warnings"]:
            issues.append("MULTI_PAGE_BRACKET")
        rag = rec.get("ragas") or {}
        if _is_valid_score(rag.get("faithfulness")) and rag["faithfulness"] < 0.8:
            issues.append(f"LOW_FAITH({rag['faithfulness']:.2f})")
        if _is_valid_score(rag.get("answer_relevancy")) and rag["answer_relevancy"] < 0.6:
            issues.append(f"LOW_RELEV({rag['answer_relevancy']:.2f})")
        if issues:
            flagged.append(f"  [{rec['id']:<12}] {', '.join(issues)}  |  {rec['question'][:60]}")

    print(f"\n--- Flagged Items to Inspect ({len(flagged)}) ---")
    if not flagged:
        print("  None — every checked item passed cleanly!")
    else:
        for line in flagged:
            print(line)

    print("\n" + "=" * 78)


# ---------------------------------------------------------------------------
# 8. CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 6: Run automated RAGAS + grounding evaluation on your RAG pipeline."
    )
    parser.add_argument("--dataset", type=Path, default=Path("eval_dataset.json"))
    parser.add_argument("--chunks", type=Path, default=Path("chunks.json"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings.npy"))
    parser.add_argument("--qdrant-path", type=Path, default=QDRANT_PATH)
    parser.add_argument(
        "--mode",
        choices=["dense", "hybrid", "dense_rerank", "hybrid_rerank"],
        default="hybrid_rerank",
        help="Retrieval pipeline mode to evaluate (default: hybrid_rerank).",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=25)
    parser.add_argument("--rerank-k", type=int, default=25)
    parser.add_argument("--model", type=str, default=None, help="Generator Gemini model.")
    parser.add_argument("--judge-model", type=str, default=None, help="RAGAS judge Gemini model.")
    parser.add_argument(
        "--per-cat",
        type=int,
        default=3,
        help="Questions per answerable category in balanced mode (default: 3 -> 12 ans + 4 traps = 16).",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate all 52 questions instead of the balanced 16-question subset.",
    )
    parser.add_argument(
        "--strictness",
        type=int,
        default=3,
        help="Number of questions generated per answer for AnswerRelevancy (default: 3).",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=2.0,
        help="Pause in seconds between Gemini API calls to stay under free-tier RPM (default: 2.0).",
    )
    parser.add_argument(
        "--cache",
        type=Path,
        default=Path("step6_answers_cache.json"),
        help="Cache file for generated answers (default: step6_answers_cache.json).",
    )
    parser.add_argument("--rebuild-answers", action="store_true")
    parser.add_argument(
        "--skip-ragas",
        action="store_true",
        help="Run fast smoke test: generation + deterministic refusal/language/citation checks only.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("step6_ragas_results.json"),
        help="Output JSON report path (default: step6_ragas_results.json).",
    )
    args = parser.parse_args()

    try:
        api_key = load_api_key()
        gen_model = args.model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
        judge_model = args.judge_model or os.getenv("GEMINI_JUDGE_MODEL", gen_model).strip()
        chunks = load_chunks(args.chunks)
        dataset = load_and_validate_dataset(args.dataset, {c["source"] for c in chunks})
        embed_model = load_embedding_model(EMBED_MODEL_NAME)
        chunk_embeddings = build_or_load_embeddings(
            chunks=chunks,
            model=embed_model,
            embeddings_path=args.embeddings,
        )
    except (EnvironmentError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    subset = select_eval_subset(dataset, run_all=args.all, per_cat=args.per_cat)
    print(
        f"Step 6 Setup: mode={args.mode} | generator={gen_model} | "
        f"judge={judge_model} | subset={len(subset)}/{len(dataset)} questions"
    )

    try:
        records = run_generation_phase(
            subset=subset,
            mode=args.mode,
            top_k=args.top_k,
            candidate_k=args.candidate_k,
            rerank_k=args.rerank_k,
            chunks=chunks,
            chunk_embeddings=chunk_embeddings,
            embed_model=embed_model,
            qdrant_path=args.qdrant_path,
            gemini_model=gen_model,
            api_key=api_key,
            cache_path=args.cache,
            rebuild_answers=args.rebuild_answers,
            delay_s=args.delay,
        )
    except RuntimeError as exc:
        print(f"\nError in Phase 1: {exc}", file=sys.stderr)
        sys.exit(1)

    det_summary = evaluate_deterministic(records)
    ragas_summary: dict[str, Any] | None = None

    def build_payload(partial: bool = False) -> dict[str, Any]:
        return {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "partial": partial,
            "mode": args.mode,
            "generator_model": gen_model,
            "judge_model": None if args.skip_ragas else judge_model,
            "embed_model": EMBED_MODEL_NAME,
            "total_evaluated": len(records),
            "deterministic_metrics": det_summary,
            "ragas_metrics": ragas_summary,
            "details": [
                {
                    "id": r["id"],
                    "question": r["question"],
                    "language": r["language"],
                    "category": r["category"],
                    "answerable": r["answerable"],
                    "answer": r["answer"],
                    "retrieved_pages": [
                        f"{c['source']}:p{c['page']}" for c in r["retrieved"]
                    ],
                    "deterministic": r["deterministic"],
                    "ragas": r.get("ragas"),
                }
                for r in records
            ],
        }

    if not args.skip_ragas:
        try:
            ragas_summary = asyncio.run(
                run_ragas_scoring(
                    records=records,
                    embed_model=embed_model,
                    api_key=api_key,
                    judge_model=judge_model,
                    strictness=args.strictness,
                    delay_s=args.delay,
                    output_path=args.output,
                    progress_payload_builder=build_payload,
                )
            )
        except RuntimeError as exc:
            print(f"\nError in Phase 2b: {exc}", file=sys.stderr)
            sys.exit(1)

    print_summary_report(
        mode=args.mode,
        records=records,
        det=det_summary,
        ragas_summary=ragas_summary,
    )

    save_json(args.output, build_payload(partial=False))
    print(f"Saved Step 6 evaluation report to: {args.output.resolve()}")


if __name__ == "__main__":
    main()