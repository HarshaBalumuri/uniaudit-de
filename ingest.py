"""
Step 1 (v1.1): Table-Aware PDF Extraction & Overlapping Chunk Builder.

Upgrades naive fixed-character splitting so multi-row admission tables
(such as RWTH Aachen's p. 2 admission table in `uni_de_09`) stay intact:
1. Preserves line breaks and detects section headings + table headers.
2. Never splits mid-line or mid-table-row.
3. Allows table blocks to stay together up to `table_max_chars` (default 1400).
4. If a table still exceeds `table_max_chars`, splits cleanly at row boundaries
   and automatically prepends the active section heading + table header to
   every continuation chunk so column context is never lost.

Usage:
    python ingest.py data_uni/ --output chunks_uni.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
from typing import Any

# Ensure German umlauts (ä, ö, ü, ß, §) print cleanly in Windows PowerShell
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

try:
    from pypdf import PdfReader
except ImportError as exc:
    print(
        f"Error: 'pypdf' is not installed ({exc}). Run: pip install pypdf",
        file=sys.stderr,
    )
    sys.exit(1)


_SECTION_HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\.?\s+[A-ZÄÖÜ].{2,90}|(?:Section|Appendix|Anhang)\s+\S.{0,80})$"
)
_TABLE_HEADER_KEYWORDS = (
    "criterion",
    "official requirement",
    "check mode",
    "source ref",
    "target intake",
    "application window",
    "office / role",
    "programme",
    "pipeline stage",
    "metric",
)


def clean_page_text(raw_text: str) -> str:
    """Normalize whitespace while preserving line breaks needed for table detection."""
    if not raw_text:
        return ""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive spaces inside lines without erasing newlines
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    # Collapse runs of >2 blank lines
    cleaned: list[str] = []
    blank_run = 0
    for line in lines:
        if not line:
            blank_run += 1
            if blank_run <= 1:
                cleaned.append("")
        else:
            blank_run = 0
            cleaned.append(line)
    return "\n".join(cleaned).strip()


def _header_keyword_hits(line: str) -> int:
    lowered = line.lower()
    return sum(1 for kw in _TABLE_HEADER_KEYWORDS if kw in lowered)


def is_table_header_line(line: str) -> bool:
    """Detect common table header lines in university guides and technical specs."""
    if _header_keyword_hits(line) >= 2:
        return True
    if "|" in line and line.count("|") >= 2:
        return True
    return False


def is_table_like_line(line: str) -> bool:
    """Heuristic check for pipe-delimited, multi-column, or structured spec rows."""
    if not line:
        return False
    if "|" in line and line.count("|") >= 2:
        return True
    if _header_keyword_hits(line) >= 2:
        return True
    # Structured criterion/spec rows often contain numbers, >=, %, CP, ECTS, or p. X
    if re.search(r"(?:>=|<=|≥|≤|\bCP\b|\bECTS\b|\bp\.\s*\d+|\b§\s*\d+)", line):
        return True
    return False


def chunk_page_table_aware(
    page_text: str,
    chunk_size: int = 800,
    overlap: int = 150,
    table_max_chars: int = 1400,
) -> list[dict[str, Any]]:
    """
    Split one page into clean, overlapping chunks while keeping table rows
    intact and re-attaching section + table headers to continuation chunks.
    """
    cleaned = clean_page_text(page_text)
    if not cleaned:
        return []

    lines = cleaned.split("\n")
    chunks: list[dict[str, Any]] = []

    current_lines: list[str] = []
    current_len = 0
    in_table = False
    active_section: str | None = None
    active_table_header: str | None = None

    def flush_chunk(table_flag: bool) -> None:
        nonlocal current_lines, current_len
        text = "\n".join(current_lines).strip()
        if text:
            chunks.append({"text": text, "has_table": table_flag})
        current_lines = []
        current_len = 0

    for line in lines:
        if _SECTION_HEADING_RE.match(line):
            # Flush before starting a brand-new section if current chunk is substantial
            if current_len >= chunk_size // 2:
                flush_chunk(in_table)
            active_section = line
            active_table_header = None
            in_table = False

        if is_table_header_line(line):
            if not in_table:
                if current_len >= chunk_size // 2:
                    flush_chunk(False)
                in_table = True
                active_table_header = line
            elif _header_keyword_hits(line) >= 2:
                # Only update header inside an active table if a genuine new header appears
                active_table_header = line
        elif not line:
            # Blank line may end a table block
            pass
        elif in_table and not is_table_like_line(line) and len(line) > 120:
            # Long narrative prose paragraph ends table mode
            in_table = False
            active_table_header = None

        limit = table_max_chars if in_table else chunk_size
        line_len = len(line) + 1

        if current_lines and (current_len + line_len > limit):
            # Save tail lines for prose overlap; for tables, re-attach header instead
            prev_lines = list(current_lines)
            flush_chunk(in_table)

            if in_table:
                prefix: list[str] = []
                if active_section:
                    prefix.append(active_section)
                if active_table_header:
                    prefix.append(active_table_header)
                # Also carry the last 1 row for boundary context
                if prev_lines and prev_lines[-1] not in prefix:
                    prefix.append(prev_lines[-1])
                current_lines = prefix
                current_len = sum(len(x) + 1 for x in current_lines)
            else:
                # Build prose overlap from trailing lines
                ov_lines: list[str] = []
                ov_len = 0
                for prev in reversed(prev_lines):
                    if ov_len + len(prev) + 1 > overlap and ov_lines:
                        break
                    ov_lines.insert(0, prev)
                    ov_len += len(prev) + 1
                if active_section and (not ov_lines or ov_lines[0] != active_section):
                    ov_lines.insert(0, active_section)
                    ov_len += len(active_section) + 1
                current_lines = ov_lines
                current_len = ov_len

        current_lines.append(line)
        current_len += line_len

    if current_lines:
        flush_chunk(in_table)

    return chunks


def ingest_pdf(
    pdf_path: Path,
    chunk_size: int = 800,
    overlap: int = 150,
    table_max_chars: int = 1400,
) -> list[dict[str, Any]]:
    """Extract and table-aware chunk every page of one PDF."""
    reader = PdfReader(str(pdf_path))
    source_name = pdf_path.name
    all_chunks: list[dict[str, Any]] = []

    for page_num, page in enumerate(reader.pages, start=1):
        raw_text = page.extract_text() or ""
        page_chunks = chunk_page_table_aware(
            raw_text,
            chunk_size=chunk_size,
            overlap=overlap,
            table_max_chars=table_max_chars,
        )
        for idx, item in enumerate(page_chunks):
            text = item["text"]
            all_chunks.append(
                {
                    "chunk_id": f"{source_name}_p{page_num}_c{idx}",
                    "source": source_name,
                    "page": page_num,
                    "chunk_index": idx,
                    "text": text,
                    "char_count": len(text),
                    "has_table": bool(item["has_table"]),
                }
            )
    return all_chunks


def ingest_directory(
    input_dir: Path,
    output_path: Path,
    chunk_size: int = 800,
    overlap: int = 150,
    table_max_chars: int = 1400,
) -> list[dict[str, Any]]:
    """Ingest all PDFs in `input_dir` and save chunks JSON to `output_path`."""
    if not input_dir.exists() or not input_dir.is_dir():
        raise FileNotFoundError(f"Input directory not found: '{input_dir.resolve()}'")

    pdf_files = sorted(input_dir.glob("*.pdf"))
    if not pdf_files:
        raise FileNotFoundError(f"No PDF files found in '{input_dir.resolve()}'")

    corpus: list[dict[str, Any]] = []
    for pdf_path in pdf_files:
        pdf_chunks = ingest_pdf(
            pdf_path,
            chunk_size=chunk_size,
            overlap=overlap,
            table_max_chars=table_max_chars,
        )
        table_count = sum(1 for c in pdf_chunks if c["has_table"])
        print(
            f"  [OK] {pdf_path.name}: {len(pdf_chunks)} chunks "
            f"({table_count} table-aware)"
        )
        corpus.extend(pdf_chunks)

    output_path.write_text(
        json.dumps(corpus, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"\nSaved {len(corpus)} total chunks -> {output_path.resolve()}")
    return corpus


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Step 1 (v1.1): Table-aware PDF extraction and chunking."
    )
    parser.add_argument(
        "input_dir",
        type=Path,
        help="Directory containing official PDF files (e.g., data_uni/).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("chunks.json"),
        help="Output JSON file path (default: chunks.json).",
    )
    parser.add_argument("--chunk-size", type=int, default=800)
    parser.add_argument("--overlap", type=int, default=150)
    parser.add_argument("--table-max-chars", type=int, default=1400)
    args = parser.parse_args()

    try:
        ingest_directory(
            input_dir=args.input_dir,
            output_path=args.output,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            table_max_chars=args.table_max_chars,
        )
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()