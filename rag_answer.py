"""
Step 4: Grounded Answer Generation with Page Citations & Follow-Up Rewriting.

This script:
1. Reuses your Step 2 dense retriever (`retrieve.py`) + cached `embeddings.npy`.
2. Formats the top-K retrieved chunks with explicit source & page metadata.
3. Detects the query language (DE / EN) and injects a strict reply-language
   and refusal instruction right next to the question.
4. Provides `rewrite_followup_query()` so multi-turn follow-ups (e.g.,
   "What is its deadline?" or "Akzeptiert sie MOI?") resolve cleanly to a
   standalone search query without introducing outside knowledge.
5. Sends ONLY retrieved excerpts + the question to Gemini with strict
   grounding, single-page citation, and refusal rules.

Usage:
    python rag_answer.py
    python rag_answer.py --query "What hash functions does BSI recommend?"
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
    from dotenv import load_dotenv
except ImportError as exc:
    print(
        f"Error: Could not import 'python-dotenv' ({exc}).\n"
        "Run: pip install google-genai python-dotenv",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    from google import genai
    from google.genai import types
except ImportError as exc:
    print(
        f"Error: Could not import 'google-genai' ({exc}).\n"
        "Run: pip install google-genai python-dotenv",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    from retrieve import (
        MODEL_NAME as EMBED_MODEL_NAME,
        build_or_load_embeddings,
        load_chunks,
        load_embedding_model,
        retrieve_top_k,
    )
except ImportError as exc:
    print(
        f"Error: Could not import from 'retrieve.py' ({exc}).\n"
        "Make sure 'rag_answer.py' is in the same folder as 'retrieve.py'.",
        file=sys.stderr,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

REFUSAL_EN = "I could not find the answer to this question in the provided documents."
REFUSAL_DE = "Ich konnte die Antwort auf diese Frage in den bereitgestellten Dokumenten nicht finden."

_GERMAN_MARKERS = frozenset(
    {
        "der", "die", "das", "den", "dem", "des", "ein", "eine", "einen", "einem",
        "einer", "und", "oder", "aber", "nicht", "auch", "für", "mit", "bei",
        "von", "zum", "zur", "auf", "aus", "über", "unter", "nach", "wie", "was",
        "wer", "wo", "wann", "warum", "welche", "welcher", "welches", "welchem",
        "welchen", "ab", "bis", "ich", "kann", "lässt", "lassen", "ist", "sind",
        "hat", "haben", "wird", "werden", "empfiehlt", "empfohlen", "unterstützt",
        "bedeutet", "wenn", "laut", "viele", "viel", "hoch", "bietet", "bieten",
        "gibt", "sollte", "darf", "mein", "meine", "werkseinstellungen",
        "zurücksetzen", "einrichten", "erreicht", "abmessungen", "fristen",
        "bewerbung", "prüfung", "wiederholungsversuche", "dort", "dafür",
    }
)

_ENGLISH_MARKERS = frozenset(
    {
        "the", "what", "which", "how", "when", "where", "why", "who", "does",
        "do", "did", "is", "are", "was", "were", "can", "could", "should",
        "would", "will", "recommend", "recommended", "recommends", "with",
        "from", "for", "and", "or", "not", "about", "this", "that", "these",
        "those", "have", "has", "many", "much", "long", "until", "support",
        "supported", "used", "use", "using", "reset", "configure", "find",
        "there", "their", "your", "my", "to", "of", "explain", "deadline",
        "requirements", "admission", "process", "its", "they", "them",
    }
)

SYSTEM_PROMPT = """You are a strict, accurate technical and regulatory documentation assistant.

RULES — FOLLOW EVERY RULE EXACTLY:
1. SOURCE-ONLY ANSWERS: Answer ONLY using facts explicitly stated in the provided document EXCERPTS. Do NOT use outside knowledge, opinions, rankings, or training memory—even for well-known facts.
2. LANGUAGE MATCHING: Always obey the REQUIRED REPLY LANGUAGE specified in the prompt (matching the user's question), even if the retrieved excerpts are in the other language. Translate explanations accurately while keeping exact technical identifiers, codes, and official terms verbatim (e.g., SHA-256, #991*15901590*, Ausschlussfrist, Auflagen, TUCaN).
3. INLINE SINGLE-PAGE CITATIONS: Every factual claim must include an inline citation in the exact format `[source, p. X]` using ONLY the `source="..."` and `page="..."` attributes from the `<excerpt>` opening tag. NEVER copy internal page references written inside the excerpt body text (such as "Guide (p. 5)" or "pp. 4-5"). Always put ONE page number per bracket (for example: `[rwth_data_science_guide.pdf, p. 2] [rwth_data_science_guide.pdf, p. 3]`, NEVER `[rwth_data_science_guide.pdf, p. 2, 3]`). Never invent or guess a page number.
4. IGNORE NON-CONTENT LISTINGS: Do NOT treat a cover page or a table-of-contents page reference as proof of an answer unless the actual content appears in an excerpt.
5. HONEST REFUSAL: If the provided excerpts do not contain enough information to answer the question, respond using the exact refusal sentence specified in the prompt. You may add one brief sentence (in the same reply language) if an excerpt explicitly states where the topic is moved (for example, to a separate webpage or document), but do NOT answer from outside knowledge.
6. PARTIAL ANSWERS: If only part of a multi-part question is supported by the excerpts, answer the supported part with citations and explicitly state which part is not found in the provided documents.
7. CONCISE & CLEAR: Keep answers focused, well-structured, and easy to verify against the cited pages."""

REWRITE_SYSTEM_PROMPT = """You rewrite conversational follow-up questions into standalone search queries for document retrieval.

RULES:
1. If the latest user question depends on earlier chat turns (e.g., pronouns like "it", "its", "they", "there", "that university", "dort", "dafür", "sie") or has minor spelling typos, rewrite it into a single clear, self-contained question.
2. If the latest question is already standalone and clear, return it unchanged (fixing obvious spelling typos only).
3. Keep the EXACT SAME LANGUAGE as the latest user question (German stays German, English stays English).
4. Do NOT answer the question and do NOT invent facts not present in the conversation.
5. Output ONLY the rewritten question — no quotes, no preamble, no explanation."""


# ---------------------------------------------------------------------------
# 1. Language Detection, Follow-Up Rewriting & Prompt Construction
# ---------------------------------------------------------------------------


def detect_query_language(query: str) -> str | None:
    """Detect whether a query is German ('de') or English ('en')."""
    q_lower = query.lower()
    tokens = re.findall(r"[a-zA-ZäöüÄÖÜß]+", q_lower)

    de_score = sum(1 for tok in tokens if tok in _GERMAN_MARKERS)
    en_score = sum(1 for tok in tokens if tok in _ENGLISH_MARKERS)

    if re.search(r"[äöüß]", q_lower):
        de_score += 2

    if de_score > en_score:
        return "de"
    if en_score > de_score:
        return "en"
    return None


def rewrite_followup_query(
    client: genai.Client,
    gemini_model: str,
    query: str,
    history: list[dict[str, str]],
) -> str:
    """
    Resolve multi-turn references (e.g. "What is its deadline?") into a
    standalone retrieval query using the last few chat turns.
    Falls back safely to `query` on any error or empty history.
    """
    cleaned = query.strip()
    if not history or not cleaned:
        return cleaned

    # Keep only the most recent 6 messages (3 turns), trimmed for fast token use
    recent = history[-6:]
    transcript_lines: list[str] = []
    for turn in recent:
        role = "User" if turn.get("role") == "user" else "Assistant"
        text = str(turn.get("content", "")).strip()
        if len(text) > 350:
            text = text[:350].rstrip() + "..."
        if text:
            transcript_lines.append(f"{role}: {text}")

    if not transcript_lines:
        return cleaned

    prompt = (
        "Conversation history:\n"
        + "\n".join(transcript_lines)
        + f"\n\nLatest user question: {cleaned}\n"
        "Standalone search question:"
    )

    try:
        response = client.models.generate_content(
            model=gemini_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=REWRITE_SYSTEM_PROMPT,
                temperature=0.0,
            ),
        )
        rewritten = (response.text or "").strip().strip('"').strip("'")
        if rewritten and len(rewritten) <= 400:
            return rewritten
    except Exception:
        pass
    return cleaned


def format_context(results: list[dict[str, Any]]) -> str:
    """Convert retrieved chunk dicts into clearly delimited XML-style blocks."""
    blocks: list[str] = []
    for item in results:
        block = (
            f'<excerpt rank="{item["rank"]}" source="{item["source"]}" '
            f'page="{item["page"]}" score="{item["score"]:.4f}">\n'
            f'{item["text"]}\n'
            f"</excerpt>"
        )
        blocks.append(block)
    return "\n\n".join(blocks)


def build_user_prompt(
    query: str,
    results: list[dict[str, Any]],
    reply_lang: str | None = None,
) -> str:
    """Combine excerpts, question, and an explicit reply-language instruction."""
    context_text = format_context(results)

    if reply_lang == "en":
        lang_instruction = (
            "REQUIRED REPLY LANGUAGE: English ONLY (do NOT reply in German, even if "
            "the excerpts are in German).\n"
            f'EXACT REFUSAL SENTENCE (if unsupported): "{REFUSAL_EN}"'
        )
    elif reply_lang == "de":
        lang_instruction = (
            "REQUIRED REPLY LANGUAGE: German ONLY (do NOT reply in English, even if "
            "the excerpts are in English).\n"
            f'EXACT REFUSAL SENTENCE (if unsupported): "{REFUSAL_DE}"'
        )
    else:
        lang_instruction = (
            "REQUIRED REPLY LANGUAGE: Match the exact language of the User Question.\n"
            f'EXACT REFUSAL SENTENCE (if unsupported): "{REFUSAL_EN}" (for English) '
            f'or "{REFUSAL_DE}" (for German).'
        )

    return (
        "Use ONLY the excerpts below to answer the user's question.\n\n"
        f"<excerpts>\n{context_text}\n</excerpts>\n\n"
        f"User Question: {query.strip()}\n"
        f"{lang_instruction}\n"
        "Answer (one [source, p. X] citation per bracket, or refuse if not supported):"
    )


# ---------------------------------------------------------------------------
# 2. Gemini API Generation
# ---------------------------------------------------------------------------


def load_api_key() -> str:
    """Load GEMINI_API_KEY from `.env` or environment variables."""
    load_dotenv()
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key or api_key == "your_api_key_here":
        raise EnvironmentError(
            "GEMINI_API_KEY is missing or still a placeholder.\n"
            "Create a '.env' file in your project root containing:\n"
            "    GEMINI_API_KEY=your_real_key_from_google_ai_studio"
        )
    return api_key


def generate_answer(
    client: genai.Client,
    gemini_model: str,
    query: str,
    results: list[dict[str, Any]],
) -> tuple[str, dict[str, int] | None]:
    """Call the Gemini API to generate a strictly grounded, cited answer."""
    reply_lang = detect_query_language(query)

    if not results:
        return (REFUSAL_DE if reply_lang == "de" else REFUSAL_EN), None

    prompt = build_user_prompt(query, results, reply_lang=reply_lang)

    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_PROMPT,
        temperature=0.0,
    )

    response = client.models.generate_content(
        model=gemini_model,
        contents=prompt,
        config=config,
    )

    answer_text = (response.text or "").strip()
    if not answer_text:
        answer_text = "[No text returned by the model—try rephrasing or checking safety/finish reason.]"

    usage: dict[str, int] | None = None
    meta = getattr(response, "usage_metadata", None)
    if meta is not None:
        usage = {
            "prompt_tokens": int(getattr(meta, "prompt_token_count", 0) or 0),
            "output_tokens": int(getattr(meta, "candidates_token_count", 0) or 0),
        }

    return answer_text, usage


def format_api_error(exc: Exception, gemini_model: str) -> str:
    """Turn common Gemini API errors into clear, beginner-friendly messages."""
    msg = str(exc)
    if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
        return (
            "Rate limit reached (HTTP 429). Free-tier API keys allow only a small "
            "number of requests per minute—wait ~15-30 seconds and try again."
        )
    if "404" in msg or "NOT_FOUND" in msg:
        return (
            f"Model '{gemini_model}' was not found (HTTP 404). Check GEMINI_MODEL in "
            "your .env file or pass --model gemini-3.5-flash-lite."
        )
    if "403" in msg or "PERMISSION_DENIED" in msg or "API_KEY_INVALID" in msg:
        return (
            "API key rejected (HTTP 403 / invalid key). Double-check GEMINI_API_KEY "
            "in your .env file (no quotes or extra spaces)."
        )
    return f"Gemini API error: {msg}"


# ---------------------------------------------------------------------------
# 3. Pretty Output for Manual Verification
# ---------------------------------------------------------------------------


def print_rag_response(
    query: str,
    answer: str,
    results: list[dict[str, Any]],
    retrieval_ms: float,
    generation_s: float,
    usage: dict[str, int] | None,
    show_context: bool = False,
    reply_lang: str | None = None,
) -> None:
    """Display the grounded answer alongside retrieved page metadata."""
    print("\n" + "=" * 72)
    print(f"QUESTION: {query}")
    print("=" * 72)

    print("\nANSWER:")
    print(answer)

    print("\n" + "-" * 72)
    print("RETRIEVED SOURCES (used as context):")
    for item in results:
        print(
            f"  #{item['rank']}  |  Score: {item['score']:.4f}  |  "
            f"{item['source']}, p. {item['page']}  [{item['chunk_id']}]"
        )

    if show_context:
        print("\n--- Full Context Sent to Gemini ---")
        for item in results:
            print(f"\n[#{item['rank']} {item['source']}, p. {item['page']}]")
            print(item["text"])

    lang_tag = reply_lang.upper() if reply_lang else "AUTO"
    timing = f"Lang: {lang_tag}  |  Retrieve: {retrieval_ms:.0f} ms  |  Generate: {generation_s:.2f} s"
    if usage:
        timing += (
            f"  |  Tokens: {usage['prompt_tokens']} in / "
            f"{usage['output_tokens']} out"
        )
    print("\n" + "-" * 72)
    print(timing)
    print("=" * 72 + "\n")


# ---------------------------------------------------------------------------
# 4. CLI & Interactive Q&A Loop
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 4: Generate cited DE/EN answers from retrieved PDF chunks via Gemini API."
    )
    parser.add_argument("--chunks", type=Path, default=Path("chunks.json"))
    parser.add_argument("--embeddings", type=Path, default=Path("embeddings.npy"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--query", type=str, default=None)
    parser.add_argument("--show-context", action="store_true")
    args = parser.parse_args()

    try:
        api_key = load_api_key()
        gemini_model = args.model or os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip()
        chunks = load_chunks(args.chunks)
        embed_model = load_embedding_model(EMBED_MODEL_NAME)
        chunk_embeddings = build_or_load_embeddings(
            chunks=chunks,
            model=embed_model,
            embeddings_path=args.embeddings,
        )
    except (EnvironmentError, FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    print(f"Gemini model ready: {gemini_model}  (top_k={args.top_k})\n")

    with genai.Client(api_key=api_key) as client:

        def run_one(user_query: str) -> None:
            reply_lang = detect_query_language(user_query)
            t0 = time.perf_counter()
            results = retrieve_top_k(
                query=user_query,
                model=embed_model,
                chunk_embeddings=chunk_embeddings,
                chunks=chunks,
                top_k=args.top_k,
            )
            retrieval_ms = (time.perf_counter() - t0) * 1000

            t1 = time.perf_counter()
            try:
                answer, usage = generate_answer(
                    client=client,
                    gemini_model=gemini_model,
                    query=user_query,
                    results=results,
                )
            except Exception as exc:
                print(f"\n[Error] {format_api_error(exc, gemini_model)}\n", file=sys.stderr)
                return
            generation_s = time.perf_counter() - t1

            print_rag_response(
                query=user_query,
                answer=answer,
                results=results,
                retrieval_ms=retrieval_ms,
                generation_s=generation_s,
                usage=usage,
                show_context=args.show_context,
                reply_lang=reply_lang,
            )

        if args.query:
            run_one(args.query)
            return

        print("Bilingual Technical RAG Assistant Ready!")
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

            run_one(user_query)


if __name__ == "__main__":
    main()