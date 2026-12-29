"""
Step 3: Evaluate Retrieval Baseline on a Labeled Bilingual Question Set.

This script:
1. Loads `eval_dataset.json` (German, English, cross-lingual, and unanswerable).
2. Reuses your Step 2 retriever (`retrieve.py`) + cached `embeddings.npy`.
3. Computes standard retrieval metrics on answerable questions:
   - Hit@1, Hit@3, Hit@5 (did an expected PDF page appear in the top K results?)
   - MRR@K (Mean Reciprocal Rank: rewards ranking the right page #1 over #4)
4. Tracks Top-1 cosine similarity scores for answerable vs. unanswerable
   questions so you can inspect the separation gap (useful for Step 4 refusals).
5. Prints a category breakdown and a diagnostic list of missed/low-rank items.
6. Saves the complete results to JSON so Step 5 can compare upgrades fairly.

Usage:
    python evaluate_retrieval.py
    python evaluate_retrieval.py --top-k 5 --output baseline_dense_results.json
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any

# Ensure German umlauts (ä, ö, ü, ß) print cleanly in Windows PowerShell
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

try:
    from retrieve import (
        MODEL_NAME,
        build_or_load_embeddings,
        load_chunks,
        load_embedding_model,
        retrieve_top_k,
    )
except ImportError as exc:
    print(
        f"Error: Could not import from 'retrieve.py' ({exc}).\n"
        "Make sure 'evaluate_retrieval.py' sits in the same folder as 'retrieve.py'.",
        file=sys.stderr,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# 1. Loading & Validating the Evaluation Dataset
# ---------------------------------------------------------------------------


def load_and_validate_dataset(
    dataset_path: Path,
    available_sources: set[str],
) -> list[dict[str, Any]]:
    """Read `eval_dataset.json` and check required fields so typos fail early."""
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Could not find '{dataset_path}'. Please create it before running Step 3."
        )

    try:
        data = json.loads(dataset_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"'{dataset_path}' is not valid JSON: {exc}") from exc

    if not isinstance(data, list) or not data:
        raise ValueError(f"'{dataset_path}' must be a non-empty JSON list.")

    seen_ids: set[str] = set()
    for idx, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            raise ValueError(f"Entry #{idx} must be a JSON object.")

        for field in ("id", "question", "language", "category", "answerable"):
            if field not in item:
                raise ValueError(f"Entry #{idx} is missing required field '{field}'.")

        item_id = str(item["id"])
        if item_id in seen_ids:
            raise ValueError(f"Duplicate question id '{item_id}' found.")
        seen_ids.add(item_id)

        if not isinstance(item["answerable"], bool):
            raise ValueError(f"'{item_id}': 'answerable' must be true or false.")

        if item["answerable"]:
            source = item.get("expected_source")
            pages = item.get("expected_pages")
            if not isinstance(source, str) or not source.strip():
                raise ValueError(f"'{item_id}': missing 'expected_source'.")
            if source not in available_sources:
                print(
                    f"[Warning] '{item_id}': expected_source '{source}' not found in "
                    f"chunks.json (available: {sorted(available_sources)}).",
                    file=sys.stderr,
                )
            if (
                not isinstance(pages, list)
                or not pages
                or not all(isinstance(p, int) and not isinstance(p, bool) for p in pages)
            ):
                raise ValueError(
                    f"'{item_id}': 'expected_pages' must be a non-empty list of integers."
                )

    return data


# ---------------------------------------------------------------------------
# 2. Scoring Helpers
# ---------------------------------------------------------------------------


def find_first_relevant_rank(
    results: list[dict[str, Any]],
    expected_source: str,
    expected_pages: set[int],
) -> int | None:
    """Return the 1-based rank of the first matching (source, page), or None."""
    for item in results:
        if item["source"] == expected_source and item["page"] in expected_pages:
            return int(item["rank"])
    return None


def safe_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def evaluate_items(
    dataset: list[dict[str, Any]],
    model: Any,
    chunk_embeddings: Any,
    chunks: list[dict[str, Any]],
    top_k: int,
) -> dict[str, Any]:
    """Run every test question through the retriever and compute metrics."""
    cutoffs = sorted({k for k in (1, 3, 5, top_k) if k <= top_k})

    details: list[dict[str, Any]] = []
    ans_ranks: list[int | None] = []
    ans_top1_scores: list[float] = []
    unans_top1_scores: list[float] = []

    by_category: dict[str, list[dict[str, Any]]] = defaultdict(list)

    print(f"Evaluating {len(dataset)} questions (top_k={top_k})...\n")

    for entry in dataset:
        results = retrieve_top_k(
            query=entry["question"],
            model=model,
            chunk_embeddings=chunk_embeddings,
            chunks=chunks,
            top_k=top_k,
        )

        top1_score = float(results[0]["score"]) if results else 0.0
        first_rank: int | None = None

        if entry["answerable"]:
            expected_pages = set(entry["expected_pages"])
            first_rank = find_first_relevant_rank(
                results=results,
                expected_source=entry["expected_source"],
                expected_pages=expected_pages,
            )
            ans_ranks.append(first_rank)
            ans_top1_scores.append(top1_score)
            rr = (1.0 / first_rank) if first_rank is not None else 0.0
        else:
            unans_top1_scores.append(top1_score)
            rr = None

        record = {
            "id": entry["id"],
            "question": entry["question"],
            "language": entry["language"],
            "category": entry["category"],
            "answerable": entry["answerable"],
            "expected_source": entry.get("expected_source"),
            "expected_pages": entry.get("expected_pages"),
            "top1_score": round(top1_score, 4),
            "first_relevant_rank": first_rank,
            "reciprocal_rank": round(rr, 4) if rr is not None else None,
            "top_results": [
                {
                    "rank": r["rank"],
                    "score": round(r["score"], 4),
                    "source": r["source"],
                    "page": r["page"],
                    "chunk_id": r["chunk_id"],
                }
                for r in results
            ],
        }
        details.append(record)
        by_category[entry["category"]].append(record)

    # Aggregate answerable retrieval metrics
    n_ans = len(ans_ranks)
    hit_at_k = {
        f"hit_at_{k}": round(
            sum(1 for r in ans_ranks if r is not None and r <= k) / n_ans, 4
        )
        if n_ans
        else 0.0
        for k in cutoffs
    }
    mrr_at_k = round(
        safe_mean([(1.0 / r) if r is not None else 0.0 for r in ans_ranks]), 4
    )

    # Aggregate per-category breakdown
    per_category: dict[str, dict[str, Any]] = {}
    for cat, items in sorted(by_category.items()):
        cat_ans = [x for x in items if x["answerable"]]
        cat_scores = [x["top1_score"] for x in items]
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
                    safe_mean(
                        [(1.0 / r) if r is not None else 0.0 for r in cat_ranks]
                    ),
                    4,
                ),
                "mean_top1_score": round(safe_mean(cat_scores), 4),
            }
        else:
            per_category[cat] = {
                "count": len(items),
                "answerable": False,
                "mean_top1_score": round(safe_mean(cat_scores), 4),
                "max_top1_score": round(max(cat_scores), 4) if cat_scores else 0.0,
            }

    # Score separation summary (answerable vs. unanswerable)
    score_stats = {
        "answerable_count": len(ans_top1_scores),
        "answerable_mean_top1": round(safe_mean(ans_top1_scores), 4),
        "answerable_min_top1": round(min(ans_top1_scores), 4)
        if ans_top1_scores
        else 0.0,
        "answerable_max_top1": round(max(ans_top1_scores), 4)
        if ans_top1_scores
        else 0.0,
        "unanswerable_count": len(unans_top1_scores),
        "unanswerable_mean_top1": round(safe_mean(unans_top1_scores), 4),
        "unanswerable_min_top1": round(min(unans_top1_scores), 4)
        if unans_top1_scores
        else 0.0,
        "unanswerable_max_top1": round(max(unans_top1_scores), 4)
        if unans_top1_scores
        else 0.0,
        "mean_score_gap": round(
            safe_mean(ans_top1_scores) - safe_mean(unans_top1_scores), 4
        )
        if (ans_top1_scores and unans_top1_scores)
        else 0.0,
    }

    return {
        "top_k": top_k,
        "total_questions": len(dataset),
        "metrics": {
            **hit_at_k,
            f"mrr_at_{top_k}": mrr_at_k,
        },
        "score_stats": score_stats,
        "per_category": per_category,
        "details": details,
    }


# ---------------------------------------------------------------------------
# 3. Reporting
# ---------------------------------------------------------------------------


def print_report(summary: dict[str, Any], label: str) -> None:
    """Print an easy-to-read baseline report in the terminal."""
    top_k = summary["top_k"]
    metrics = summary["metrics"]
    stats = summary["score_stats"]

    print("=" * 72)
    print(f"RETRIEVAL EVALUATION REPORT  |  Run: {label}")
    print("=" * 72)
    print(
        f"Total questions: {summary['total_questions']} "
        f"({stats['answerable_count']} answerable, "
        f"{stats['unanswerable_count']} unanswerable)"
    )

    if summary["total_questions"] < 50:
        print(
            f"[Reminder] You have {summary['total_questions']}/50 questions. "
            "Expand eval_dataset.json to 50+ to lock in your official Step 3 baseline!"
        )

    print("\n--- Overall Answerable Retrieval Metrics ---")
    for key, val in metrics.items():
        pretty_key = key.upper().replace("_AT_", "@")
        print(f"  {pretty_key:<10}: {val:.4f}  ({val * 100:.1f}%)")

    print("\n--- Top-1 Cosine Score Distribution ---")
    if stats["answerable_count"]:
        print(
            f"  Answerable   : mean {stats['answerable_mean_top1']:.4f}  "
            f"(min {stats['answerable_min_top1']:.4f} | max {stats['answerable_max_top1']:.4f})"
        )
    if stats["unanswerable_count"]:
        print(
            f"  Unanswerable : mean {stats['unanswerable_mean_top1']:.4f}  "
            f"(min {stats['unanswerable_min_top1']:.4f} | max {stats['unanswerable_max_top1']:.4f})"
        )
    if stats["answerable_count"] and stats["unanswerable_count"]:
        print(f"  Mean gap     : {stats['mean_score_gap']:.4f}")
        if stats["answerable_min_top1"] > stats["unanswerable_max_top1"]:
            mid = (stats["answerable_min_top1"] + stats["unanswerable_max_top1"]) / 2
            print(f"  Clean split! Midpoint between min(ans) & max(unans): {mid:.4f}")
        else:
            print(
                "  Overlap detected: some unanswerable scores >= lowest answerable score "
                "(common in dense-only retrieval; Step 4 prompt refusal handles this too)."
            )

    print("\n--- Breakdown by Category ---")
    print(f"  {'Category':<24} {'N':>3}  {'Hit@1':>7}  {f'Hit@{top_k}':>7}  {f'MRR@{top_k}':>7}  {'Mean Top1':>9}")
    print("  " + "-" * 64)
    for cat, info in summary["per_category"].items():
        if info["answerable"]:
            print(
                f"  {cat:<24} {info['count']:>3}  "
                f"{info['hit_at_1']:>7.3f}  "
                f"{info[f'hit_at_{top_k}']:>7.3f}  "
                f"{info[f'mrr_at_{top_k}']:>7.3f}  "
                f"{info['mean_top1_score']:>9.4f}"
            )
        else:
            print(
                f"  {cat:<24} {info['count']:>3}  "
                f"{'n/a':>7}  {'n/a':>7}  {'n/a':>7}  "
                f"{info['mean_top1_score']:>9.4f} (max {info['max_top1_score']:.4f})"
            )

    # Diagnostic view: show answerable questions that were missed or ranked below #1
    imperfect = [
        d
        for d in summary["details"]
        if d["answerable"] and d["first_relevant_rank"] != 1
    ]
    print(f"\n--- Questions Not Ranked #1 ({len(imperfect)}) ---")
    if not imperfect:
        print("  Every answerable question hit rank #1!")
    else:
        for d in imperfect:
            rank_str = (
                f"Rank #{d['first_relevant_rank']}"
                if d["first_relevant_rank"] is not None
                else f"MISS (not in top {top_k})"
            )
            got = ", ".join(
                f"{r['source']}:p{r['page']} ({r['score']:.3f})"
                for r in d["top_results"][:3]
            )
            print(f"\n  [{d['id']}] {rank_str}  |  {d['category']}")
            print(f"    Q       : {d['question']}")
            print(f"    Expected: {d['expected_source']} pages {d['expected_pages']}")
            print(f"    Top 3   : {got}")

    print("\n" + "=" * 72)


# ---------------------------------------------------------------------------
# 4. CLI Entry Point
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 3: Run retrieval evaluation and save baseline metrics."
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        default=Path("eval_dataset.json"),
        help="Path to evaluation dataset JSON (default: eval_dataset.json).",
    )
    parser.add_argument(
        "--chunks",
        type=Path,
        default=Path("chunks.json"),
        help="Path to chunks JSON from Step 1 (default: chunks.json).",
    )
    parser.add_argument(
        "--embeddings",
        type=Path,
        default=Path("embeddings.npy"),
        help="Path to cached bge-m3 embeddings from Step 2 (default: embeddings.npy).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("baseline_dense_results.json"),
        help="Output JSON report path (default: baseline_dense_results.json).",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top chunks retrieved per question (default: 5).",
    )
    parser.add_argument(
        "--label",
        type=str,
        default="step3_baseline_bge_m3_dense",
        help="Name for this evaluation run (saved in the report).",
    )
    args = parser.parse_args()

    try:
        chunks = load_chunks(args.chunks)
        available_sources = {c["source"] for c in chunks}
        dataset = load_and_validate_dataset(args.dataset, available_sources)
        model = load_embedding_model(MODEL_NAME)
        chunk_embeddings = build_or_load_embeddings(
            chunks=chunks,
            model=model,
            embeddings_path=args.embeddings,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    summary = evaluate_items(
        dataset=dataset,
        model=model,
        chunk_embeddings=chunk_embeddings,
        chunks=chunks,
        top_k=args.top_k,
    )
    summary["label"] = args.label
    summary["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
    summary["model"] = MODEL_NAME

    print_report(summary, label=args.label)

    args.output.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"Saved detailed results to: {args.output.resolve()}")


if __name__ == "__main__":
    main()