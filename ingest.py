"""
Step 1: PDF Text Extraction & Chunking for German-English Technical RAG.

This script:
1. Extracts text page-by-page from one or more PDFs using `pypdf`.
2. Preserves 1-based page numbers and source filenames for later citations.
3. Cleans common PDF extraction artifacts (like hyphenated line breaks).
4. Splits each page into overlapping chunks while trying to keep paragraphs
   and sentences intact.
5. Saves the chunks to a UTF-8 JSON file (preserving German umlauts: ä, ö, ü, ß).

Usage:
    python ingest.py path/to/document.pdf
    python ingest.py path/to/pdf_folder --chunk-size 800 --overlap 150
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import re
import sys

try:
    from pypdf import PdfReader
except ImportError:
    print(
        "Error: 'pypdf' is not installed. Run: pip install pypdf",
        file=sys.stderr,
    )
    sys.exit(1)


# ---------------------------------------------------------------------------
# 1. Data Structure
# ---------------------------------------------------------------------------


@dataclass
class DocumentChunk:
    """Represents one searchable chunk of text with citation metadata."""

    chunk_id: str  # Deterministic ID, e.g. "manual.pdf_p3_c0"
    source: str  # Original PDF filename (for citations)
    page: int  # 1-based page number (matches what readers see)
    chunk_index: int  # 0-based chunk index on that page
    text: str  # Cleaned chunk text
    char_count: int  # Helpful for inspecting chunk size distribution


# ---------------------------------------------------------------------------
# 2. Text Cleaning
# ---------------------------------------------------------------------------


def clean_pdf_text(raw_text: str) -> str:
    """
    Normalize noisy PDF text while keeping paragraph breaks intact.

    Technical PDFs (especially German and English manuals) often contain:
    - Words hyphenated across line breaks (e.g., "Steuerungs-\nsystem").
    - Windows (\r\n) or stray carriage returns.
    - Excessive spaces or blank lines.
    """
    if not raw_text:
        return ""

    # Standardize all line endings to '\n'
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

    # Rejoin words split across lines with a hyphen when followed by a lowercase
    # letter (e.g., "Anwen-\ndung" -> "Anwendung", "configu-\nration" -> "configuration").
    # Keeping the lowercase check avoids accidentally breaking intentional German
    # hyphenated compounds like "TCP-\nVerbindung" or "E-\nMail".
    text = re.sub(r"-\n([a-zäöüß])", r"\1", text)

    # Collapse multiple spaces or tabs within a line into a single space
    text = re.sub(r"[ \t]+", " ", text)

    # Trim whitespace around newlines
    text = re.sub(r" *\n *", "\n", text)

    # Collapse 3 or more consecutive newlines into a standard paragraph break
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


# ---------------------------------------------------------------------------
# 3. Recursive Text Splitting with Overlap
# ---------------------------------------------------------------------------


def _get_overlap_tail(text: str, overlap: int) -> str:
    """
    Return up to `overlap` trailing characters from `text`, snapping forward
    to a word boundary so the next chunk doesn't begin in the middle of a word.
    """
    if overlap <= 0 or not text:
        return ""
    if len(text) <= overlap:
        return text

    tail = text[-overlap:]
    first_space = tail.find(" ")
    if first_space != -1 and first_space < len(tail) - 1:
        return tail[first_space + 1 :]
    return tail


def _split_keeping_separator(text: str, separator: str) -> list[str]:
    """
    Split `text` by `separator` while keeping the separator attached to the
    end of each piece so we don't lose sentence punctuation or newlines.
    """
    raw_parts = text.split(separator)
    pieces: list[str] = []
    for idx, part in enumerate(raw_parts):
        # Re-attach the separator to every part except the final one
        piece = part + separator if idx < len(raw_parts) - 1 else part
        if piece:
            pieces.append(piece)
    return pieces


def split_text_recursively(
    text: str,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
    separators: tuple[str, ...] = ("\n\n", "\n", ". ", "? ", "! ", " ", ""),
) -> list[str]:
    """
    Split `text` into chunks up to `chunk_size` characters with `chunk_overlap`.

    Strategy:
    - Try splitting on larger natural boundaries first (paragraphs -> lines ->
      sentences -> spaces -> raw characters).
    - Pack smaller pieces together until adding the next piece would exceed
      `chunk_size`.
    - Carry over a small overlapping tail from the previous chunk so facts
      near a chunk boundary are not lost during retrieval.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be a positive integer.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    # Pick the coarsest separator that actually appears in this text
    chosen_sep = ""
    remaining_seps: tuple[str, ...] = ()
    for idx, sep in enumerate(separators):
        if sep == "" or sep in cleaned:
            chosen_sep = sep
            remaining_seps = separators[idx + 1 :]
            break

    # Fallback: no natural separator found -> fixed character sliding window
    if chosen_sep == "":
        step = chunk_size - chunk_overlap
        return [
            cleaned[start : start + chunk_size].strip()
            for start in range(0, len(cleaned), step)
            if cleaned[start : start + chunk_size].strip()
        ]

    # Split into pieces; recursively refine any piece that is still too long
    initial_pieces = _split_keeping_separator(cleaned, chosen_sep)
    normalized_pieces: list[str] = []
    for piece in initial_pieces:
        if len(piece) <= chunk_size:
            normalized_pieces.append(piece)
        else:
            # Piece is still bigger than chunk_size -> break it down further
            sub_chunks = split_text_recursively(
                piece,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
                separators=remaining_seps or ("",),
            )
            normalized_pieces.extend(sub_chunks)

    # Greedily merge pieces into chunks while preserving overlap
    chunks: list[str] = []
    current_pieces: list[str] = []
    current_len = 0

    for piece in normalized_pieces:
        piece_len = len(piece)

        if current_pieces and (current_len + piece_len > chunk_size):
            # Finalize the current chunk
            finished_chunk = "".join(current_pieces).strip()
            if finished_chunk:
                chunks.append(finished_chunk)

            # Build overlap for the next chunk from the end of current_pieces
            overlap_pieces: list[str] = []
            overlap_len = 0
            max_allowed_overlap = min(chunk_overlap, chunk_size - piece_len)

            for prev_piece in reversed(current_pieces):
                if overlap_len + len(prev_piece) <= max_allowed_overlap:
                    overlap_pieces.insert(0, prev_piece)
                    overlap_len += len(prev_piece)
                else:
                    break

            # If even one previous piece didn't fit in the overlap budget,
            # take a word-aligned character tail from the finished chunk.
            if not overlap_pieces and max_allowed_overlap > 20 and finished_chunk:
                tail = _get_overlap_tail(finished_chunk, max_allowed_overlap - 1)
                if tail:
                    overlap_pieces = [tail + " "]
                    overlap_len = len(tail) + 1

            current_pieces = overlap_pieces
            current_len = overlap_len

        current_pieces.append(piece)
        current_len += piece_len

    # Flush the final chunk
    if current_pieces:
        final_chunk = "".join(current_pieces).strip()
        if final_chunk:
            chunks.append(final_chunk)

    return chunks


# ---------------------------------------------------------------------------
# 4. PDF Extraction Pipeline
# ---------------------------------------------------------------------------


def extract_and_chunk_pdf(
    pdf_path: Path,
    chunk_size: int = 800,
    chunk_overlap: int = 150,
) -> tuple[list[DocumentChunk], dict[str, int]]:
    """
    Extract text from every page of `pdf_path` and split each page into chunks.

    Note: We chunk *within* each page rather than merging all pages together.
    That keeps page-number citations 100% accurate!
    """
    chunks: list[DocumentChunk] = []
    stats = {"total_pages": 0, "empty_pages": 0, "total_chunks": 0}

    try:
        reader = PdfReader(str(pdf_path))
    except Exception as exc:
        raise RuntimeError(f"Failed to read PDF '{pdf_path}': {exc}") from exc

    stats["total_pages"] = len(reader.pages)

    # Start at 1 so page numbers match PDF viewers and human citations
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            raw_text = page.extract_text() or ""
        except Exception as exc:
            print(
                f"  [Warning] Could not extract page {page_num} of "
                f"'{pdf_path.name}': {exc}",
                file=sys.stderr,
            )
            stats["empty_pages"] += 1
            continue

        cleaned_text = clean_pdf_text(raw_text)
        if not cleaned_text:
            # Common for cover pages, blank pages, or scanned images without OCR
            stats["empty_pages"] += 1
            continue

        page_chunks = split_text_recursively(
            cleaned_text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        for chunk_idx, chunk_text in enumerate(page_chunks):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{pdf_path.name}_p{page_num}_c{chunk_idx}",
                    source=pdf_path.name,
                    page=page_num,
                    chunk_index=chunk_idx,
                    text=chunk_text,
                    char_count=len(chunk_text),
                )
            )

    stats["total_chunks"] = len(chunks)
    return chunks, stats


def collect_pdf_files(input_path: Path) -> list[Path]:
    """Return a sorted list of PDF paths from either a single file or a folder."""
    if not input_path.exists():
        raise FileNotFoundError(f"Path not found: '{input_path}'")

    if input_path.is_file():
        if input_path.suffix.lower() != ".pdf":
            raise ValueError(f"Expected a .pdf file, got: '{input_path.name}'")
        return [input_path]

    pdf_files = sorted(input_path.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No .pdf files found in folder: '{input_path}'")
    return pdf_files


# ---------------------------------------------------------------------------
# 5. CLI Entry Point & Inspection Output
# ---------------------------------------------------------------------------


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 1: Extract PDF text with page numbers and split into chunks."
    )
    parser.add_argument(
        "input_path",
        type=Path,
        help="Path to a single PDF file or a folder containing PDFs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("chunks.json"),
        help="Output JSON file path (default: chunks.json).",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=800,
        help="Target max characters per chunk (default: 800).",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=150,
        help="Character overlap between adjacent chunks (default: 150).",
    )
    parser.add_argument(
        "--preview",
        type=int,
        default=3,
        help="Number of sample chunks to print for visual inspection (default: 3).",
    )
    args = parser.parse_args()

    try:
        pdf_files = collect_pdf_files(args.input_path)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)

    all_chunks: list[DocumentChunk] = []

    print(f"Processing {len(pdf_files)} PDF file(s)...\n")
    for pdf_path in pdf_files:
        try:
            file_chunks, stats = extract_and_chunk_pdf(
                pdf_path,
                chunk_size=args.chunk_size,
                chunk_overlap=args.overlap,
            )
            all_chunks.extend(file_chunks)
            print(
                f"  - {pdf_path.name}: {stats['total_pages']} pages "
                f"({stats['empty_pages']} empty/non-text) -> "
                f"{stats['total_chunks']} chunks"
            )
        except RuntimeError as exc:
            print(f"  [Error] {exc}", file=sys.stderr)

    if not all_chunks:
        print(
            "\nNo text chunks were extracted. Check if your PDF is a scanned "
            "image (which requires OCR) rather than selectable text.",
            file=sys.stderr,
        )
        sys.exit(1)

    # Save with UTF-8 and ensure_ascii=False so German characters (ä, ö, ü, ß)
    # stay human-readable inside chunks.json.
    args.output.write_text(
        json.dumps([asdict(c) for c in all_chunks], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    lengths = [c.char_count for c in all_chunks]
    print("\n--- Summary ---")
    print(f"Total chunks saved : {len(all_chunks)}")
    print(f"Min / Avg / Max len: {min(lengths)} / {sum(lengths) // len(lengths)} / {max(lengths)} chars")
    print(f"Output file        : {args.output.resolve()}")

    print(f"\n--- Preview (first {min(args.preview, len(all_chunks))} chunks) ---")
    for chunk in all_chunks[: args.preview]:
        print(
            f"\n[{chunk.chunk_id}] (Page {chunk.page}, {chunk.char_count} chars)\n"
            f"{'-' * 60}\n"
            f"{chunk.text}"
        )


if __name__ == "__main__":
    main()