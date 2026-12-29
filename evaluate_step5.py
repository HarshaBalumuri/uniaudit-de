"""
Step 5: Fair Ablation Benchmark — Measure Every Retrieval Upgrade!

Compares retrieval stages on the exact same 52-question `eval_dataset.json`:
  1. Qdrant Dense (`bge-m3` cosine)
  2. Qdrant + BM25 Hybrid (Reciprocal Rank Fusion)
  3. Qdrant + BM25 + Multilingual Reranker (`BAAI/bge-reranker-v2-m3`)

Prints:
- Side-by-side summary table (Hit@1, Hit@3, Hit@5, MRR@5, Avg Latency, Deltas)
- Answerable vs. Unanswerable score separation check
- Per-category breakdown (DE->DE, EN->EN, EN->DE, DE->EN)
- Exact questions that improved or regressed between stages!
- Saves complete results to `step5_ablation_results.json`.

Usage:
    # Fast check FIRST (~5 seconds, no reranker download yet!):
    python evaluate_step5.py --skip-rerank

    # Full 3-stage ablation benchmark (downloads bge-reranker-v2-m3 on first run):
    python evaluate_step5.py

    # Faster CPU rerank pass if 25 candidates feels slow:
    python evaluate_step5.py --rerank-k 15
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

# Ensure German umlauts (ä, ö, ü, ß) print cleanly in Windows PowerShell
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

try:
    import numpy as np
except ImportError:
    print("Error: 'numpy' is missing.", file=sys.stderr)
    sys.exit(1)

try:
    from evaluate_retrieval import (
        find_first_relevant_rank,
        load_and_validate_dataset,
        safe_mean,
    )
    from hybrid_retrieve import (
        COLLECTION_NAME,
        QDRANT_PATH,
        RERANKER_MODEL_NAME,
        HybridRetriever,
    )
    from retrieve import (
        MODEL_NAME as EMBED_MODEL_NAME,
        build_or_load_embeddings,
        load_chunks,
        load_embedding_model,
    )
except ImportError as exc:
    print(f"Error importing project modules: {exc}", file=sys.stderr)
    sys.exit(1)


# ---------------------------------------------------------------------------
# 1. Single-Stage Evaluation
# ---------------------------------------------------------------------------


def evaluate_mode(
    retriever: HybridRetriever,
    dataset: list[dict[str, Any]],
    query_vecs: dict[str, np.ndarray],
    mode: str,
    stage_label: str,
    top_k: int = 5,
    candidate_k: int = 25,
    rerank_k: int = 25,
    rerank_batch_size: int = 8,
) -> dict[str, Any]:
    """Run one retrieval mode across all questions and compute metrics."""
    cutoffs = sorted({k for k in (1, 3, 5, top_k) if k <= top_k})
    details: list[dict[str, Any]] = []
    ans_ranks: list[int | None] = []
    ans_scores: list[float] = []
    unans_scores: list[float] = []
    latencies_ms: list[float] = []
    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)

    total = len(dataset)
    print(f"\nRunning [{stage_label}] on {total} questions (mode={mode})...", flush=True)
    stage_t0 = time.perf_counter()

    for idx, entry in enumerate(dataset, start=1):
        t0 = time.perf_counter()
        results = retriever.retrieve(
            query=entry["question"],
            top_k=top_k,
            mode=mode,
            candidate_k=candidate_k,
            rerank_k=rerank_k,
            rerank_batch_size=rerank_batch_size,
            query_vec=query_vecs[entry["id"]],
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000
        latencies_ms.append(elapsed_ms)

        top1_score = float(results[0]["score"]) if results else 0.0
        first_rank: int | None = None

        if entry["answerable"]:
            first_rank = find_first_relevant_rank(
                results=results,
                expected_source=entry["expected_source"],
                expected_pages=set(entry["expected_pages"]),
            )
            ans_ranks.append(first_rank)
            ans_scores.append(top1_score)
            rr = (1.0 / first_rank) if first_rank is not None else 0.0
        else:
            unans_scores.append(top1_score)
            rr = None

        record = {
            "id": entry["id"],
            "question": entry["question"],
            "category": entry["category"],
            "answerable": entry["answerable"],
            "expected_source": entry.get("expected_source"),
            "expected_pages": entry.get("expected_pages"),
            "top1_score": round(top1_score, 4),
            "first_relevant_rank": first_rank,
            "reciprocal_rank": round(rr, 4) if rr is not None else None,
            "latency_ms": round(elapsed_ms, 1),
            "top_results": [
                {
                    "rank": r["rank"],
                    "score": round(r["score"], 4),
                    "source": r["source"],
                    "page": r["page"],
                    "dense_rank": r["dense_rank"],
                    "bm25_rank": r["bm25_rank"],
                }
                for r in results
            ],
        }
        details.append(record)
        by_category[entry["category"]].append(record)

        # Print live flushed progress during slower rerank passes
        if "rerank" in mode and (idx == 1 or idx % 5 == 0 or idx == total):
            done_s = time.perf_counter() - stage_t0
            eta_s = (done_s / idx) * (total - idx)
            print(
                f"  [{idx:>2}/{total}] {entry['id']:<13} "
                f"({elapsed_ms:>6.0f} ms | elapsed {done_s:>5.1f}s | ETA {eta_s:>5.1f}s)",
                flush=True,
            )

    n_ans = len(ans_ranks)
    metrics = {
        **{
            f"hit_at_{k}": round(
                sum(1 for r in ans_ranks if r is not None and r <= k) / n_ans, 4
            )
            if n_ans
            else 0.0
            for k in cutoffs
        },
        f"mrr_at_{top_k}": round(
            safe_mean([(1.0 / r) if r is not None else 0.0 for r in ans_ranks]), 4
        ),
    }

    per_category: dict[str, dict[str, Any]] = {}
    for cat, items in sorted(by_category.items()):
        cat_ans = [x for x in items if x["answerable"]]
        if cat_ans:
            cat_ranks = [x["first_relevant_rank"] for x in cat_ans]
            per_category[cat] = {
                "count": len(items),
                "answerable": True,
                "hit_at_1": round(
                    sum(1 for r in cat_ranks if r is not None and r <= 1) / len(cat_ans),
                    4,
                ),
                f"hit_at_{top_k}": round(
                    sum(1 for r in cat_ranks if r is not None and r <= top_k)
                    / len(cat_ans),
                    4,
                ),
                f"mrr_at_{top_k}": round(
                    safe_mean([(1.0 / r) if r is not None else 0.0 for r in cat_ranks]),
                    4,
                ),
            }
        else:
            cat_scores = [x["top1_score"] for x in items]
            per_category[cat] = {
                "count": len(items),
                "answerable": False,
                "mean_top1_score": round(safe_mean(cat_scores), 4),
                "max_top1_score": round(max(cat_scores), 4) if cat_scores else 0.0,
            }

    score_stats = {
        "answerable_mean": round(safe_mean(ans_scores), 4),
        "answerable_min": round(min(ans_scores), 4) if ans_scores else 0.0,
        "answerable_max": round(max(ans_scores), 4) if ans_scores else 0.0,
        "unanswerable_mean": round(safe_mean(unans_scores), 4),
        "unanswerable_min": round(min(unans_scores), 4) if unans_scores else 0.0,
        "unanswerable_max": round(max(unans_scores), 4) if unans_scores else 0.0,
        "mean_gap": round(safe_mean(ans_scores) - safe_mean(unans_scores), 4),
        "clean_split": bool(
            ans_scores and unans_scores and min(ans_scores) > max(unans_scores)
        ),
    }

    total_s = time.perf_counter() - stage_t0
    print(
        f"  Done in {total_s:.1f}s  ->  "
        f"Hit@1: {metrics['hit_at_1'] * 100:.1f}%  |  "
        f"Hit@{top_k}: {metrics[f'hit_at_{top_k}'] * 100:.1f}%  |  "
        f"MRR@{top_k}: {metrics[f'mrr_at_{top_k}']:.4f}",
        flush=True,
    )

    return {
        "stage_label": stage_label,
        "mode": mode,
        "top_k": top_k,
        "candidate_k": candidate_k,
        "rerank_k": rerank_k if "rerank" in mode else None,
        "avg_latency_ms": round(safe_mean(latencies_ms), 1),
        "total_time_s": round(total_s, 1),
        "metrics": metrics,
        "score_stats": score_stats,
        "per_category": per_category,
        "details": details,
    }


# ---------------------------------------------------------------------------
# 2. Side-by-Side Comparison Reporting
# ---------------------------------------------------------------------------


def _fmt_rank(rank: int | None) -> str:
    return f"#{rank}" if rank is not None else "MISS"


def print_comparison_report(
    stages: list[dict[str, Any]],
    baseline_ref: dict[str, Any] | None,
    top_k: int,
) -> None:
    """Print a clean side-by-side ablation table ready for your README!"""
    print("\n" + "=" * 78)
    print("STEP 5 RETRIEVAL ABLATION REPORT  (52-Question Bilingual Benchmark)")
    print("=" * 78)

    if baseline_ref:
        bm = baseline_ref["metrics"]
        print(
            f"Reference Step 3 Baseline (NumPy dense):  "
            f"Hit@1={bm['hit_at_1']*100:.1f}%  |  "
            f"Hit@3={bm['hit_at_3']*100:.1f}%  |  "
            f"Hit@{top_k}={bm[f'hit_at_{top_k}']*100:.1f}%  |  "
            f"MRR@{top_k}={bm[f'mrr_at_{top_k}']:.4f}"
        )

    print(
        f"\n  {'Pipeline Stage':<30} {'Hit@1':>7} {'Hit@3':>7} "
        f"{f'Hit@{top_k}':>7} {f'MRR@{top_k}':>8} {'Avg ms':>8}"
    )
    print("  " + "-" * 72)

    base_metrics = baseline_ref["metrics"] if baseline_ref else stages[0]["metrics"]

    for st in stages:
        m = st["metrics"]
        print(
            f"  {st['stage_label']:<30} "
            f"{m['hit_at_1']*100:>6.1f}% "
            f"{m.get('hit_at_3', 0)*100:>6.1f}% "
            f"{m[f'hit_at_{top_k}']*100:>6.1f}% "
            f"{m[f'mrr_at_{top_k}']:>8.4f} "
            f"{st['avg_latency_ms']:>7.0f}"
        )

    final = stages[-1]
    fm = final["metrics"]
    print("\n  Delta (Latest Stage vs. Reference Dense Baseline):")
    print(
        f"    Hit@1 : {(fm['hit_at_1'] - base_metrics['hit_at_1'])*100:+.1f} pp   |  "
        f"Hit@3 : {(fm.get('hit_at_3', 0) - base_metrics.get('hit_at_3', 0))*100:+.1f} pp   |  "
        f"Hit@{top_k} : {(fm[f'hit_at_{top_k}'] - base_metrics[f'hit_at_{top_k}'])*100:+.1f} pp   |  "
        f"MRR@{top_k} : {fm[f'mrr_at_{top_k}'] - base_metrics[f'mrr_at_{top_k}']:+.4f}"
    )

    # Category comparison (especially cross-lingual Hit@1!)
    print(f"\n--- Hit@1 by Category ---")
    cats = ["de_to_de", "en_to_en", "cross_lingual_en_de", "cross_lingual_de_en"]
    header = f"  {'Category':<24}" + "".join(f"{s['stage_label'][:14]:>16}" for s in stages)
    print(header)
    print("  " + "-" * (24 + 16 * len(stages)))
    for cat in cats:
        row = f"  {cat:<24}"
        for st in stages:
            info = st["per_category"].get(cat)
            row += f"{info['hit_at_1']*100:>15.1f}%" if info else f"{'n/a':>16}"
        print(row)

    # Score separation (very useful for deciding if a reranker cutoff works!)
    print("\n--- Top-1 Score Separation (Answerable vs. Unanswerable) ---")
    for st in stages:
        ss = st["score_stats"]
        split_msg = "CLEAN SPLIT!" if ss["clean_split"] else "overlap"
        print(
            f"  {st['stage_label']:<30} "
            f"Ans: {ss['answerable_mean']:.4f} (min {ss['answerable_min']:.4f})  |  "
            f"Unans: {ss['unanswerable_mean']:.4f} (max {ss['unanswerable_max']:.4f})  |  "
            f"Gap: {ss['mean_gap']:.4f} [{split_msg}]"
        )

    # Show exact wins & regressions: Stage 1 (Dense) vs Final Stage
    first_map = {d["id"]: d for d in stages[0]["details"] if d["answerable"]}
    final_map = {d["id"]: d for d in final["details"] if d["answerable"]}

    wins: list[tuple[str, int | None, int | None, str]] = []
    drops: list[tuple[str, int | None, int | None, str]] = []

    for qid, d_first in first_map.items():
        d_final = final_map[qid]
        r0 = d_first["first_relevant_rank"]
        r1 = d_final["first_relevant_rank"]
        if r0 == r1:
            continue
        # Rank number lower is better; None means miss (worst = 999)
        s0 = r0 if r0 is not None else 999
        s1 = r1 if r1 is not None else 999
        if s1 < s0:
            wins.append((qid, r0, r1, d_first["question"]))
        else:
            drops.append((qid, r0, r1, d_first["question"]))

    print(f"\n--- Changes: {stages[0]['stage_label']}  ->  {final['stage_label']} ---")
    print(f"  Improved ({len(wins)}):")
    if not wins:
        print("    (none)")
    for qid, r0, r1, q in wins:
        print(f"    + [{qid:<12}] {_fmt_rank(r0):>4} -> {_fmt_rank(r1):<4}  {q[:68]}")

    print(f"\n  Regressed ({len(drops)}):")
    if not drops:
        print("    (none — zero regressions!)")
    for qid, r0, r1, q in drops:
        print(f"    - [{qid:<12}] {_fmt_rank(r0):>4} -> {_fmt_rank(r1):<4}  {q[:68]}")

    # Remaining non-#1 questions in the final stage
    remaining = [
        d for d in final["details"] if d["answerable"] and d["first_relevant_rank"] != 1
    ]
    print(f"\n--- Remaining Not Ranked #1 in {final['stage_label']} ({len(remaining)}) ---")
    for d in remaining:
        top3 = ", ".join(
            f"{r['source']}:p{r['page']}({r['score']:.3f})" for r in d["top_results"][:3]
        )
        print(
            f"  [{d['id']}] {_fmt_rank(d['first_relevant_rank'])} | expected {d['expected_pages']} | top3: {top3}"
        )

    print("\n" + "=" * 78)


# ---------------------------------------------------------------------------
# 3. Main CLI
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 5: Benchmark Qdrant Dense vs. BM25 Hybrid vs. Reranker."
    )
    parser.add_argument("--dataset", type=Path, default=Path("eval_dataset.json"))
    parser.add_argument("--chunks", type=Path, default=Path("chunks.json"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings.npy"))
    parser.add_argument("--qdrant-path", type=Path, default=QDRANT_PATH)
    parser.add_argument("--baseline", type=Path, default=Path("baseline_dense_results.json"))
    parser.add_argument("--output", type=Path, default=Path("step5_ablation_results.json"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=25)
    parser.add_argument("--rerank-k", type=int, default=25)
    parser.add_argument("--rerank-batch-size", type=int, default=8)
    parser.add_argument("--rebuild-qdrant", action="store_true")
    parser.add_argument(
        "--skip-rerank",
        action="store_true",
        help="Run only Qdrant Dense & Qdrant+BM25 (fast ~5s check, no reranker download).",
    )
    parser.add_argument(
        "--include-dense-rerank",
        action="store_true",
        help="Also run Qdrant Dense + Reranker (without BM25) as a 4th ablation row.",
    )
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    available_sources = {c["source"] for c in chunks}
    dataset = load_and_validate_dataset(args.dataset, available_sources)

    embed_model = load_embedding_model(EMBED_MODEL_NAME)
    chunk_embeddings = build_or_load_embeddings(
        chunks=chunks,
        model=embed_model,
        embeddings_path=args.embeddings,
    )

    # Pre-encode all 52 questions ONCE so query encoding isn't repeated across stages
    print(f"Pre-encoding {len(dataset)} benchmark questions once...", flush=True)
    raw_vecs = embed_model.encode(
        [d["question"] for d in dataset],
        batch_size=16,
        normalize_embeddings=True,
        convert_to_numpy=True,
        show_progress_bar=False,
    )
    query_vecs = {
        entry["id"]: np.asarray(vec, dtype=np.float32)
        for entry, vec in zip(dataset, raw_vecs)
    }

    baseline_ref: dict[str, Any] | None = None
    if args.baseline.exists():
        try:
            baseline_ref = json.loads(args.baseline.read_text(encoding="utf-8"))
        except Exception:
            baseline_ref = None

    stage_plan: list[tuple[str, str]] = [
        ("1. Qdrant Dense", "dense"),
        ("2. Qdrant + BM25 (RRF)", "hybrid"),
    ]
    if not args.skip_rerank:
        if args.include_dense_rerank:
            stage_plan.append(("2b. Qdrant Dense + Rerank", "dense_rerank"))
        stage_plan.append(("3. Hybrid + bge-reranker", "hybrid_rerank"))

    stages: list[dict[str, Any]] = []

    with HybridRetriever(
        chunks=chunks,
        embeddings=chunk_embeddings,
        embed_model=embed_model,
        qdrant_path=args.qdrant_path,
        collection_name=COLLECTION_NAME,
        rebuild_qdrant=args.rebuild_qdrant,
    ) as retriever:
        if not args.skip_rerank:
            retriever.ensure_reranker()

        for stage_label, mode in stage_plan:
            result = evaluate_mode(
                retriever=retriever,
                dataset=dataset,
                query_vecs=query_vecs,
                mode=mode,
                stage_label=stage_label,
                top_k=args.top_k,
                candidate_k=args.candidate_k,
                rerank_k=args.rerank_k,
                rerank_batch_size=args.rerank_batch_size,
            )
            stages.append(result)

    print_comparison_report(stages=stages, baseline_ref=baseline_ref, top_k=args.top_k)

    payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "embed_model": EMBED_MODEL_NAME,
        "reranker_model": None if args.skip_rerank else RERANKER_MODEL_NAME,
        "dataset": str(args.dataset),
        "total_questions": len(dataset),
        "stages": stages,
    }
    args.output.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved ablation report to: {args.output.resolve()}")


if __name__ == "__main__":
    main()