"""
Step 5: Hybrid Retrieval (Qdrant Dense + BM25 Lexical + RRF) & Reranking.

This module upgrades Step 2's flat NumPy cosine search into a production-style
multi-stage bilingual retrieval pipeline:
1. Dense search   : Local persistent Qdrant vector store (`BAAI/bge-m3`, cosine)
                    with optional payload metadata filtering (`source_filter`).
2. Lexical search : `rank-bm25` (BM25Okapi) with a DE/EN technical tokenizer
                    that preserves exact codes (`PTG.2`, `AES-256`, `#96*1*`,
                    `ML-KEM-768`, `169.254.1.1`) AND splits sub-tokens.
3. Fusion         : Reciprocal Rank Fusion (RRF) combining dense + BM25 ranks
                    without needing raw score calibration.
4. Reranking      : Multilingual cross-encoder `BAAI/bge-reranker-v2-m3` that
                    reads `(query, chunk)` jointly to push cover pages / ToCs
                    down and lift the true answer paragraph to #1.

Usage:
    # Build local Qdrant DB (reusing embeddings.npy) & test interactively:
    python hybrid_retrieve.py --mode hybrid

    # Test full pipeline with reranker:
    python hybrid_retrieve.py --mode hybrid_rerank

    # Run a single query and see dense/BM25/RRF/rerank ranks side-by-side:
    python hybrid_retrieve.py --mode hybrid_rerank --query "What is the max active power of the FRITZ!Box 7690?"
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

# Ensure German umlauts (ä, ö, ü, ß) print cleanly in Windows PowerShell
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

try:
    import numpy as np
except ImportError:
    print("Error: 'numpy' is missing. Run: pip install sentence-transformers", file=sys.stderr)
    sys.exit(1)

try:
    import torch
    from sentence_transformers import CrossEncoder
except ImportError as exc:
    print(
        f"Error: 'sentence-transformers' / PyTorch import failed ({exc}).",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance,
        FieldCondition,
        Filter,
        MatchValue,
        PointStruct,
        VectorParams,
    )
except ImportError as exc:
    print(
        f"Error: 'qdrant-client' is not installed ({exc}).\n"
        "Run: pip install qdrant-client rank-bm25",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    from rank_bm25 import BM25Okapi
except ImportError as exc:
    print(
        f"Error: 'rank-bm25' is not installed ({exc}).\n"
        "Run: pip install qdrant-client rank-bm25",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    from retrieve import (
        MODEL_NAME as EMBED_MODEL_NAME,
        build_or_load_embeddings,
        detect_device,
        load_chunks,
        load_embedding_model,
    )
except ImportError as exc:
    print(
        f"Error: Could not import from 'retrieve.py' ({exc}).\n"
        "Make sure 'hybrid_retrieve.py' is in the same folder as 'retrieve.py'.",
        file=sys.stderr,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

COLLECTION_NAME = "bilingual_docs"
QDRANT_PATH = Path("qdrant_db")
RERANKER_MODEL_NAME = "BAAI/bge-reranker-v2-m3"
DEFAULT_RRF_K = 60

# Ultra-common DE/EN function words filtered lightly for BM25 so questions
# don't match unrelated chunks on words like "what" or "welche".
# Technical codes, short abbreviations (kw, dh, iv, os), and numbers are kept!
_BM25_STOPWORDS = frozenset(
    {
        # English
        "the", "and", "or", "for", "with", "from", "that", "this", "these",
        "those", "what", "which", "when", "where", "why", "who", "how",
        "does", "do", "did", "is", "are", "was", "were", "be", "been",
        "can", "could", "should", "would", "will", "have", "has", "had",
        "you", "your", "my", "our", "their", "to", "of", "in", "on", "at",
        "by", "as", "an", "a", "it", "its", "not", "no", "also", "any",
        "all", "some", "many", "much",
        # German
        "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen",
        "einem", "einer", "und", "oder", "aber", "nicht", "auch", "für",
        "mit", "bei", "von", "zum", "zur", "auf", "aus", "über", "unter",
        "nach", "vor", "wie", "was", "wer", "wo", "wann", "warum", "welche",
        "welcher", "welches", "welchem", "welchen", "ich", "sie", "wir",
        "man", "ist", "sind", "war", "hat", "haben", "wird", "werden",
        "kann", "können", "lässt", "lassen", "darf", "sich", "es", "im",
        "am", "an", "zu", "als", "noch", "nur", "sehr", "um", "bis", "ab",
    }
)


# ---------------------------------------------------------------------------
# 1. Technical DE/EN Tokenizer for BM25
# ---------------------------------------------------------------------------

# Matches compound technical identifiers including umlauts, digits, and
# punctuation common in cryptography, university regulations & router docs.
_COMPOUND_TOKEN_RE = re.compile(
    r"[#*/]?[a-z0-9äöüß]+(?:[.\-*#/_!][a-z0-9äöüß]+)*[#*]?"
)
_SUB_TOKEN_RE = re.compile(r"[a-z0-9äöüß]+")


def tokenize_technical(text: str) -> list[str]:
    """
    Tokenize German/English technical text for BM25 lexical search.

    Example:
        "AES-256 and PTG.2" -> ["aes-256", "aes", "256", "ptg.2", "ptg", "2"]
        "#96*1*"            -> ["#96*1*", "96", "1"]

    Emitting BOTH compound tokens and split sub-tokens guarantees exact code
    matches AND partial keyword matches (e.g., query "AES" hits "AES-256").
    """
    if not text:
        return []

    tokens: list[str] = []
    lowered = text.lower()

    for match in _COMPOUND_TOKEN_RE.finditer(lowered):
        compound = match.group(0)
        if len(compound) == 1 and not compound.isdigit():
            continue

        if compound not in _BM25_STOPWORDS:
            tokens.append(compound)

        parts = _SUB_TOKEN_RE.findall(compound)
        if len(parts) > 1:
            for part in parts:
                if (len(part) >= 2 or part.isdigit()) and part not in _BM25_STOPWORDS:
                    tokens.append(part)

    return tokens


# ---------------------------------------------------------------------------
# 2. Local Persistent Qdrant Vector Store Setup
# ---------------------------------------------------------------------------


def create_qdrant_client(
    qdrant_path: Path = QDRANT_PATH,
    qdrant_url: str | None = None,
) -> QdrantClient:
    """
    Connect to either a Qdrant server (via `qdrant_url` or `QDRANT_URL` env var,
    used in Docker Compose) or a zero-setup local on-disk database.
    """
    url = (qdrant_url or os.getenv("QDRANT_URL", "")).strip()
    if url:
        print(f"Connecting to Qdrant server at '{url}'...")
        return QdrantClient(url=url)

    qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(qdrant_path))


def ensure_qdrant_collection(
    client: QdrantClient,
    chunks: list[dict[str, Any]],
    embeddings: np.ndarray,
    collection_name: str = COLLECTION_NAME,
    rebuild: bool = False,
    batch_size: int = 128,
) -> None:
    """
    Create and populate the Qdrant collection if missing, mismatched, or rebuilt.
    Reuses cached `embeddings.npy` directly so indexing takes < 2 seconds.
    """
    vector_dim = int(embeddings.shape[1])

    if client.collection_exists(collection_name) and not rebuild:
        existing_count = client.count(collection_name=collection_name, exact=True).count
        if existing_count == len(chunks):
            print(
                f"Qdrant collection '{collection_name}' ready "
                f"({existing_count} points, dim={vector_dim})."
            )
            return
        print(
            f"[Notice] Qdrant collection '{collection_name}' has {existing_count} points "
            f"but chunks JSON has {len(chunks)}. Rebuilding collection..."
        )

    if client.collection_exists(collection_name):
        client.delete_collection(collection_name)

    client.create_collection(
        collection_name=collection_name,
        vectors_config=VectorParams(size=vector_dim, distance=Distance.COSINE),
    )

    print(
        f"Indexing {len(chunks)} chunks into Qdrant collection '{collection_name}'..."
    )
    t0 = time.perf_counter()

    for start in range(0, len(chunks), batch_size):
        end = min(start + batch_size, len(chunks))
        points = [
            PointStruct(
                id=idx,
                vector=embeddings[idx].tolist(),
                payload={
                    "chunk_id": chunks[idx]["chunk_id"],
                    "source": chunks[idx]["source"],
                    "page": int(chunks[idx]["page"]),
                    "chunk_index": int(chunks[idx]["chunk_index"]),
                    "text": chunks[idx]["text"],
                    "char_count": int(chunks[idx].get("char_count", len(chunks[idx]["text"]))),
                },
            )
            for idx in range(start, end)
        ]
        client.upsert(collection_name=collection_name, points=points)

    elapsed = time.perf_counter() - t0
    print(f"Indexed {len(chunks)} points into Qdrant in {elapsed:.2f}s.")


# ---------------------------------------------------------------------------
# 3. Reciprocal Rank Fusion (RRF)
# ---------------------------------------------------------------------------


def reciprocal_rank_fusion(
    dense_hits: list[tuple[int, float]],
    bm25_hits: list[tuple[int, float]],
    rrf_k: int = DEFAULT_RRF_K,
) -> list[dict[str, Any]]:
    """
    Combine ranked lists from Qdrant (dense) and BM25 (lexical) using RRF:

        RRF_score(d) = sum_r [ 1 / (k + rank_r(d)) ]
    """
    fused: dict[int, dict[str, Any]] = {}

    for rank, (doc_idx, score) in enumerate(dense_hits, start=1):
        entry = fused.setdefault(
            doc_idx,
            {
                "doc_idx": doc_idx,
                "rrf_score": 0.0,
                "dense_rank": None,
                "dense_score": None,
                "bm25_rank": None,
                "bm25_score": None,
            },
        )
        entry["rrf_score"] += 1.0 / (rrf_k + rank)
        entry["dense_rank"] = rank
        entry["dense_score"] = float(score)

    for rank, (doc_idx, score) in enumerate(bm25_hits, start=1):
        entry = fused.setdefault(
            doc_idx,
            {
                "doc_idx": doc_idx,
                "rrf_score": 0.0,
                "dense_rank": None,
                "dense_score": None,
                "bm25_rank": None,
                "bm25_score": None,
            },
        )
        entry["rrf_score"] += 1.0 / (rrf_k + rank)
        entry["bm25_rank"] = rank
        entry["bm25_score"] = float(score)

    ranked = sorted(
        fused.values(),
        key=lambda x: (x["rrf_score"], x["dense_score"] or -1.0),
        reverse=True,
    )
    return ranked


# ---------------------------------------------------------------------------
# 4. Loading the Multilingual Cross-Encoder Reranker
# ---------------------------------------------------------------------------


def load_reranker_model(
    model_name: str = RERANKER_MODEL_NAME,
    max_length: int = 512,
) -> CrossEncoder:
    """Load `BAAI/bge-reranker-v2-m3` with explicit Sigmoid activation."""
    device = detect_device()
    print(
        f"Loading reranker model '{model_name}' on device: {device.upper()} "
        f"(max_length={max_length})..."
    )
    t0 = time.perf_counter()

    try:
        reranker = CrossEncoder(
            model_name,
            device=device,
            max_length=max_length,
            activation_fn=torch.nn.Sigmoid(),
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load reranker '{model_name}'. Check your internet connection "
            f"(first run downloads ~2.2 GB weights): {exc}"
        ) from exc

    elapsed = time.perf_counter() - t0
    print(f"Reranker loaded in {elapsed:.1f}s.\n")
    return reranker


# ---------------------------------------------------------------------------
# 5. Reusable HybridRetriever Class
# ---------------------------------------------------------------------------


class HybridRetriever:
    """
    Unified retriever supporting 4 ablation modes + optional PDF source filtering:
      - 'dense'         : Qdrant cosine search only
      - 'hybrid'        : Qdrant dense + BM25 lexical fused via RRF
      - 'dense_rerank'  : Qdrant dense -> Cross-Encoder rerank
      - 'hybrid_rerank' : Qdrant dense + BM25 RRF -> Cross-Encoder rerank
    """

    def __init__(
        self,
        chunks: list[dict[str, Any]],
        embeddings: np.ndarray,
        embed_model: Any,
        qdrant_path: Path = QDRANT_PATH,
        qdrant_url: str | None = None,
        collection_name: str = COLLECTION_NAME,
        rebuild_qdrant: bool = False,
        reranker_model: CrossEncoder | None = None,
        reranker_model_name: str = RERANKER_MODEL_NAME,
        rrf_k: int = DEFAULT_RRF_K,
    ) -> None:
        self.chunks = chunks
        self.embed_model = embed_model
        self.collection_name = collection_name
        self.rrf_k = rrf_k
        self.reranker_model_name = reranker_model_name
        self.reranker = reranker_model

        self.qdrant_client = create_qdrant_client(
            qdrant_path=qdrant_path,
            qdrant_url=qdrant_url,
        )
        ensure_qdrant_collection(
            client=self.qdrant_client,
            chunks=chunks,
            embeddings=embeddings,
            collection_name=collection_name,
            rebuild=rebuild_qdrant,
        )

        t0 = time.perf_counter()
        self._tokenized_corpus = [tokenize_technical(c["text"]) for c in chunks]
        self.bm25 = BM25Okapi(self._tokenized_corpus)
        print(
            f"BM25 lexical index built over {len(chunks)} chunks in "
            f"{(time.perf_counter() - t0) * 1000:.0f} ms.\n"
        )

    def ensure_reranker(self, max_length: int = 512) -> CrossEncoder:
        """Lazily load `BAAI/bge-reranker-v2-m3` only when a rerank mode is used."""
        if self.reranker is None:
            self.reranker = load_reranker_model(
                model_name=self.reranker_model_name,
                max_length=max_length,
            )
        return self.reranker

    def close(self) -> None:
        """Close the local Qdrant storage lock cleanly (important on Windows!)."""
        try:
            self.qdrant_client.close()
        except Exception:
            pass

    def __enter__(self) -> HybridRetriever:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def search_dense(
        self,
        query: str,
        limit: int = 25,
        query_vec: np.ndarray | None = None,
        source_filter: str | None = None,
    ) -> list[tuple[int, float]]:
        """Query Qdrant using cosine similarity (with optional `source` payload filter)."""
        if query_vec is None:
            query_vec = self.embed_model.encode(
                query.strip(),
                normalize_embeddings=True,
                convert_to_numpy=True,
            ).astype(np.float32)

        qdrant_filter = (
            Filter(
                must=[
                    FieldCondition(
                        key="source",
                        match=MatchValue(value=source_filter),
                    )
                ]
            )
            if source_filter
            else None
        )

        response = self.qdrant_client.query_points(
            collection_name=self.collection_name,
            query=query_vec.tolist(),
            query_filter=qdrant_filter,
            limit=min(max(limit, 1), len(self.chunks)),
            with_payload=False,
        )
        return [(int(pt.id), float(pt.score)) for pt in response.points]

    def search_bm25(
        self,
        query: str,
        limit: int = 25,
        source_filter: str | None = None,
    ) -> list[tuple[int, float]]:
        """
        Query BM25Okapi and return positive-scoring (doc_idx, score) pairs,
        optionally restricted to chunks from `source_filter`.
        """
        query_tokens = tokenize_technical(query)
        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)
        sorted_indices = np.argsort(scores)[::-1]
        cap = min(max(limit, 1), len(self.chunks))

        hits: list[tuple[int, float]] = []
        for idx in sorted_indices:
            i = int(idx)
            sc = float(scores[i])
            if sc <= 0.0:
                break
            if source_filter and self.chunks[i]["source"] != source_filter:
                continue
            hits.append((i, sc))
            if len(hits) >= cap:
                break
        return hits

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        mode: str = "hybrid_rerank",
        candidate_k: int = 25,
        rerank_k: int = 25,
        rerank_batch_size: int = 8,
        query_vec: np.ndarray | None = None,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve the top-K chunks using the selected pipeline mode and optional
        `source_filter` (exact PDF filename).
        """
        valid_modes = {"dense", "hybrid", "dense_rerank", "hybrid_rerank"}
        if mode not in valid_modes:
            raise ValueError(f"Unknown mode '{mode}'. Choose from: {sorted(valid_modes)}")

        cleaned = query.strip()
        if not cleaned:
            return []

        pool_k = max(candidate_k, rerank_k, top_k)

        dense_hits = self.search_dense(
            cleaned,
            limit=pool_k,
            query_vec=query_vec,
            source_filter=source_filter,
        )

        if mode == "dense":
            candidates = [
                {
                    "doc_idx": doc_idx,
                    "score": float(score),
                    "dense_rank": rank,
                    "dense_score": float(score),
                    "bm25_rank": None,
                    "bm25_score": None,
                    "rrf_score": None,
                    "rerank_score": None,
                }
                for rank, (doc_idx, score) in enumerate(dense_hits[:top_k], start=1)
            ]
        elif mode == "dense_rerank":
            candidates = [
                {
                    "doc_idx": doc_idx,
                    "score": float(score),
                    "dense_rank": rank,
                    "dense_score": float(score),
                    "bm25_rank": None,
                    "bm25_score": None,
                    "rrf_score": None,
                    "rerank_score": None,
                }
                for rank, (doc_idx, score) in enumerate(dense_hits[:rerank_k], start=1)
            ]
        else:
            bm25_hits = self.search_bm25(
                cleaned,
                limit=pool_k,
                source_filter=source_filter,
            )
            fused = reciprocal_rank_fusion(dense_hits, bm25_hits, rrf_k=self.rrf_k)
            cutoff = rerank_k if mode == "hybrid_rerank" else top_k
            candidates = [
                {
                    **item,
                    "score": float(item["rrf_score"]),
                    "rerank_score": None,
                }
                for item in fused[:cutoff]
            ]

        if mode in {"dense_rerank", "hybrid_rerank"} and candidates:
            reranker = self.ensure_reranker()
            pairs = [(cleaned, self.chunks[c["doc_idx"]]["text"]) for c in candidates]
            rerank_scores = reranker.predict(
                pairs,
                batch_size=rerank_batch_size,
                show_progress_bar=False,
            )
            for cand, r_score in zip(candidates, rerank_scores):
                val = float(r_score)
                cand["rerank_score"] = val
                cand["score"] = val

            candidates.sort(key=lambda x: x["rerank_score"], reverse=True)

        results: list[dict[str, Any]] = []
        for rank, cand in enumerate(candidates[:top_k], start=1):
            chunk = self.chunks[cand["doc_idx"]]
            results.append(
                {
                    "rank": rank,
                    "score": cand["score"],
                    "chunk_id": chunk["chunk_id"],
                    "source": chunk["source"],
                    "page": int(chunk["page"]),
                    "text": chunk["text"],
                    "dense_rank": cand["dense_rank"],
                    "dense_score": cand["dense_score"],
                    "bm25_rank": cand["bm25_rank"],
                    "bm25_score": cand["bm25_score"],
                    "rrf_score": cand["rrf_score"],
                    "rerank_score": cand["rerank_score"],
                }
            )
        return results


# ---------------------------------------------------------------------------
# 6. CLI Inspection Helper
# ---------------------------------------------------------------------------


def print_hybrid_results(
    query: str,
    results: list[dict[str, Any]],
    mode: str,
    elapsed_ms: float,
    max_chars: int = 360,
) -> None:
    """Display retrieved chunks along with dense/BM25/RRF/rerank ranks."""
    print(f"\nQuery ({mode}): {query}")
    print("=" * 72)

    if not results:
        print("No results found.")
        return

    for item in results:
        snippet = item["text"]
        if max_chars > 0 and len(snippet) > max_chars:
            snippet = snippet[:max_chars].rstrip() + "..."

        trace_parts: list[str] = []
        if item["dense_rank"] is not None:
            trace_parts.append(f"D:#{item['dense_rank']}({item['dense_score']:.3f})")
        if item["bm25_rank"] is not None:
            trace_parts.append(f"B:#{item['bm25_rank']}({item['bm25_score']:.2f})")
        if item["rrf_score"] is not None:
            trace_parts.append(f"RRF:{item['rrf_score']:.4f}")
        if item["rerank_score"] is not None:
            trace_parts.append(f"RR:{item['rerank_score']:.4f}")
        trace = " | ".join(trace_parts)

        print(
            f"\n#{item['rank']}  |  {item['source']} (p. {item['page']})  |  {trace}"
        )
        print("-" * 72)
        print(snippet)

    print("\n" + "=" * 72)
    print(f"(Retrieved in {elapsed_ms:.0f} ms)\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 5: Qdrant + BM25 Hybrid Search & Multilingual Reranker."
    )
    parser.add_argument("--chunks", type=Path, default=Path("chunks.json"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings.npy"))
    parser.add_argument("--qdrant-path", type=Path, default=QDRANT_PATH)
    parser.add_argument("--rebuild-qdrant", action="store_true")
    parser.add_argument(
        "--mode",
        choices=["dense", "hybrid", "dense_rerank", "hybrid_rerank"],
        default="hybrid",
        help="Retrieval mode to test (default: hybrid).",
    )
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--candidate-k", type=int, default=25)
    parser.add_argument("--rerank-k", type=int, default=25)
    parser.add_argument("--source", type=str, default=None, help="Optional PDF filename filter.")
    parser.add_argument("--query", type=str, default=None)
    args = parser.parse_args()

    chunks = load_chunks(args.chunks)
    embed_model = load_embedding_model(EMBED_MODEL_NAME)
    embeddings = build_or_load_embeddings(
        chunks=chunks,
        model=embed_model,
        embeddings_path=args.embeddings,
    )

    with HybridRetriever(
        chunks=chunks,
        embeddings=embeddings,
        embed_model=embed_model,
        qdrant_path=args.qdrant_path,
        rebuild_qdrant=args.rebuild_qdrant,
    ) as retriever:
        if args.mode in {"dense_rerank", "hybrid_rerank"}:
            retriever.ensure_reranker()

        if args.query:
            t0 = time.perf_counter()
            results = retriever.retrieve(
                query=args.query,
                top_k=args.top_k,
                mode=args.mode,
                candidate_k=args.candidate_k,
                rerank_k=args.rerank_k,
                source_filter=args.source,
            )
            print_hybrid_results(
                args.query, results, args.mode, (time.perf_counter() - t0) * 1000
            )
            return

        print(f"Interactive Step 5 Retrieval Ready!  [mode={args.mode}]")
        print("Ask in German or English (type 'exit' or 'quit' to stop).\n")

        while True:
            try:
                user_query = input("Question > ").strip()
            except (KeyboardInterrupt, EOFError):
                print("\nExiting.")
                break

            if not user_query:
                continue
            if user_query.lower() in {"exit", "quit", "q"}:
                print("Goodbye!")
                break

            t0 = time.perf_counter()
            results = retriever.retrieve(
                query=user_query,
                top_k=args.top_k,
                mode=args.mode,
                candidate_k=args.candidate_k,
                rerank_k=args.rerank_k,
                source_filter=args.source,
            )
            print_hybrid_results(
                user_query, results, args.mode, (time.perf_counter() - t0) * 1000
            )


if __name__ == "__main__":
    main()