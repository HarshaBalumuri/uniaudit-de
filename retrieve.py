"""
Step 2: Dense Embeddings (BAAI/bge-m3) & Top-K Retrieval for Bilingual RAG.

This script:
1. Loads the text chunks created in Step 1 (`chunks.json`).
2. Loads the multilingual embedding model `BAAI/bge-m3` via `sentence-transformers`.
3. Encodes all chunks into normalized 1024-dimensional vectors and caches them
   in `embeddings.npy` so you don't have to re-embed on every search.
4. Embeds any German or English question and finds the Top-K most similar chunks
   using Cosine Similarity (via a fast NumPy dot product).

Usage:
    # First run (builds embeddings.npy, then opens interactive search):
    python retrieve.py

    # Run a single question directly from the terminal:
    python retrieve.py --query "How do I reset the FRITZ!Box to factory settings?" --top-k 5

    # Force re-embedding if you ever add new PDFs and re-run ingest.py:
    python retrieve.py --rebuild
"""

from __future__ import annotations

import argparse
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
    print(
        "Error: 'numpy' is not installed. Run: pip install sentence-transformers",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    import torch
    from sentence_transformers import SentenceTransformer
except ImportError:
    print(
        "Error: 'sentence-transformers' (and PyTorch) are not installed.\n"
        "Run: pip install sentence-transformers",
        file=sys.stderr,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

MODEL_NAME = "BAAI/bge-m3"


# ---------------------------------------------------------------------------
# 1. Loading Chunks from Step 1
# ---------------------------------------------------------------------------


def load_chunks(chunks_path: Path) -> list[dict[str, Any]]:
    """Read the JSON list of chunks produced by Step 1 (`ingest.py`)."""
    if not chunks_path.exists():
        raise FileNotFoundError(
            f"Could not find '{chunks_path}'. Please run Step 1 (ingest.py) first."
        )

    try:
        data = json.loads(chunks_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"'{chunks_path}' is not valid JSON: {exc}") from exc

    if not isinstance(data, list) or not data:
        raise ValueError(f"'{chunks_path}' is empty or has an unexpected format.")

    return data


# ---------------------------------------------------------------------------
# 2. Loading the bge-m3 Model
# ---------------------------------------------------------------------------


def detect_device() -> str:
    """
    Pick the fastest available hardware automatically:
    - 'cuda' for NVIDIA GPUs
    - 'mps' for Apple Silicon Macs
    - 'cpu' otherwise
    """
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_embedding_model(model_name: str = MODEL_NAME) -> SentenceTransformer:
    """
    Download (first run only, ~2.2 GB) and load `BAAI/bge-m3`.

    Why `bge-m3`?
    - Supports 100+ languages with strong German, English, and cross-lingual
      retrieval (e.g., asking in English and finding a German paragraph).
    - Handles up to 8192 tokens per input (way more than older 512-token models).
    - Unlike older BGE v1.5 models, `bge-m3` does NOT require adding a special
      instruction prefix in front of queries.
    """
    device = detect_device()
    print(f"Loading embedding model '{model_name}' on device: {device.upper()}...")
    start = time.perf_counter()

    try:
        model = SentenceTransformer(model_name, device=device)
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load model '{model_name}'. Check your internet connection "
            f"(needed on the first run to download weights): {exc}"
        ) from exc

    elapsed = time.perf_counter() - start
    print(f"Model loaded in {elapsed:.1f}s.\n")
    return model


# ---------------------------------------------------------------------------
# 3. Building & Caching Chunk Embeddings
# ---------------------------------------------------------------------------


def build_or_load_embeddings(
    chunks: list[dict[str, Any]],
    model: SentenceTransformer,
    embeddings_path: Path,
    batch_size: int = 16,
    rebuild: bool = False,
) -> np.ndarray:
    """
    Load cached chunk embeddings from disk if valid, otherwise compute and save them.

    Important math detail:
    We pass `normalize_embeddings=True` so every vector has L2 length = 1.0.
    When two vectors have length 1.0, their Cosine Similarity is simply their
    dot product (A · B), which NumPy computes in milliseconds!
    """
    if embeddings_path.exists() and not rebuild:
        try:
            cached = np.load(embeddings_path)
            if cached.ndim == 2 and cached.shape[0] == len(chunks):
                print(
                    f"Loaded cached embeddings from '{embeddings_path}' "
                    f"(shape: {cached.shape}, dtype: {cached.dtype}).\n"
                )
                return cached
            print(
                f"[Notice] Cached embeddings ({cached.shape[0]} rows) do not match "
                f"chunks.json ({len(chunks)} chunks). Rebuilding embeddings..."
            )
        except Exception as exc:
            print(f"[Warning] Could not read '{embeddings_path}' ({exc}). Rebuilding...")

    texts = [chunk["text"] for chunk in chunks]
    print(
        f"Embedding {len(texts)} chunks with batch_size={batch_size}...\n"
        f"(On CPU this may take a few minutes; results are saved to '{embeddings_path}' "
        f"so future runs are instant!)"
    )

    start = time.perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=batch_size,
        show_progress_bar=True,
        normalize_embeddings=True,
        convert_to_numpy=True,
    )
    # float32 keeps file size compact (~4.5 MB for 1,134 chunks x 1024 dims)
    embeddings = np.asarray(embeddings, dtype=np.float32)

    np.save(embeddings_path, embeddings)
    elapsed = time.perf_counter() - start
    print(
        f"\nSaved {embeddings.shape[0]} embeddings (dim={embeddings.shape[1]}) "
        f"to '{embeddings_path}' in {elapsed:.1f}s.\n"
    )
    return embeddings


# ---------------------------------------------------------------------------
# 4. Top-K Semantic Retrieval
# ---------------------------------------------------------------------------


def retrieve_top_k(
    query: str,
    model: SentenceTransformer,
    chunk_embeddings: np.ndarray,
    chunks: list[dict[str, Any]],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """
    Embed a user question and return the `top_k` highest-scoring chunks.

    Steps:
    1. Encode the query into a normalized 1024-dim vector.
    2. Compute dot product with all chunk vectors -> cosine similarity scores
       in the range [-1.0, 1.0] (higher = more semantically similar).
    3. Sort descending and return the top K chunks with their scores.
    """
    if not query.strip():
        return []

    query_vec = model.encode(
        query.strip(),
        normalize_embeddings=True,
        convert_to_numpy=True,
    ).astype(np.float32)

    # Matrix-vector multiplication: (N, 1024) @ (1024,) -> (N,) similarity scores
    scores = chunk_embeddings @ query_vec

    # Clamp top_k so we never ask for more chunks than exist
    k = min(max(top_k, 1), len(chunks))

    # Sort indices from highest score to lowest
    top_indices = np.argsort(scores)[::-1][:k]

    results: list[dict[str, Any]] = []
    for rank, idx in enumerate(top_indices, start=1):
        chunk = chunks[int(idx)]
        results.append(
            {
                "rank": rank,
                "score": float(scores[int(idx)]),
                "chunk_id": chunk["chunk_id"],
                "source": chunk["source"],
                "page": chunk["page"],
                "text": chunk["text"],
            }
        )
    return results


def print_results(query: str, results: list[dict[str, Any]], max_chars: int = 450) -> None:
    """Pretty-print retrieved chunks with scores and page citations."""
    print(f"\nQuery: {query}")
    print("=" * 72)

    if not results:
        print("No results found.")
        return

    for item in results:
        snippet = item["text"]
        if max_chars > 0 and len(snippet) > max_chars:
            snippet = snippet[:max_chars].rstrip() + "..."

        print(
            f"\n#{item['rank']}  |  Score: {item['score']:.4f}  |  "
            f"Source: {item['source']} (Page {item['page']})  |  [{item['chunk_id']}]"
        )
        print("-" * 72)
        print(snippet)

    print("\n" + "=" * 72)


# ---------------------------------------------------------------------------
# 5. CLI & Interactive Search Loop
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 2: Embed chunks with BAAI/bge-m3 and retrieve top matches."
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
        help="Path to save/load cached NumPy embeddings (default: embeddings.npy).",
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Optional single query to run and exit. Omit for interactive mode.",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=5,
        help="Number of top matching chunks to return (default: 5).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Embedding batch size. Lower to 8 if RAM is tight (default: 16).",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Force recomputing embeddings even if embeddings.npy already exists.",
    )
    parser.add_argument(
        "--full-text",
        action="store_true",
        help="Print the entire chunk text instead of truncating at 450 chars.",
    )
    args = parser.parse_args()

    try:
        chunks = load_chunks(args.chunks)
        model = load_embedding_model(MODEL_NAME)
        chunk_embeddings = build_or_load_embeddings(
            chunks=chunks,
            model=model,
            embeddings_path=args.embeddings,
            batch_size=args.batch_size,
            rebuild=args.rebuild,
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    max_chars = 0 if args.full_text else 450

    # Single-query mode
    if args.query:
        results = retrieve_top_k(
            query=args.query,
            model=model,
            chunk_embeddings=chunk_embeddings,
            chunks=chunks,
            top_k=args.top_k,
        )
        print_results(args.query, results, max_chars=max_chars)
        return

    # Interactive mode so you can test German, English, cross-lingual & unanswerable questions
    print("Interactive Retrieval Mode Ready!")
    print("Ask a question in German or English (type 'exit' or 'quit' to stop).\n")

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

        start = time.perf_counter()
        results = retrieve_top_k(
            query=user_query,
            model=model,
            chunk_embeddings=chunk_embeddings,
            chunks=chunks,
            top_k=args.top_k,
        )
        elapsed_ms = (time.perf_counter() - start) * 1000
        print_results(user_query, results, max_chars=max_chars)
        print(f"(Retrieved in {elapsed_ms:.1f} ms)\n")


if __name__ == "__main__":
    main()