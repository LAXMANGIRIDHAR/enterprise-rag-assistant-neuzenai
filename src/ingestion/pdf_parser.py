"""
PDF ingestion for the Q2 2026 quality audit report.

Design decision: two different chunk shapes from the same page.

1. Prose sections (Summary; Findings & Recommendations) become one chunk each,
   split on numbered headings, same rationale as the DOCX section chunking.

2. The audit log table becomes one chunk PER ROW, not one chunk for the whole
   table. Reasoning: questions like "which SKU had the longest excursion" or
   "how many times was VM-2090 flagged" are answered by comparing/counting
   individual rows -- if the whole table is one chunk, retrieval either returns
   all of it (fine for a tiny table, but doesn't scale and dilutes embedding
   similarity for a query about one specific SKU) or a fixed-size splitter cuts
   it at an arbitrary row boundary and detaches a row from its own header labels.
   One row = one self-contained chunk, same pattern as the CSV product rows.

Known extraction artifact (documented here rather than silently patched): the
"Disposition" column for the DF-1001 row extracts as "Held fi Released after
retest" -- this is very likely a "→" (rightwards arrow) glyph in the source PDF
that pdfplumber's cmap decodes as the ligature "fi" instead. We leave the raw
extracted text as-is (rather than guess-and-replace) and flag it in metadata
so a downstream reader knows this field's exact text may not be 100% clean --
this is exactly the kind of PDF-parsing failure mode worth surfacing honestly
in the evaluation report rather than silently working around.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)


AUDIT_TABLE_HEADERS = ["SKU", "Product", "Date", "Excursion Duration",
                        "Threshold (SOP-QA-014)", "Disposition", "Repeat in Q2?"]


def _clean_cell(cell: str | None) -> str:
    if cell is None:
        return ""
    text = re.sub(r"\s+", " ", cell.replace("\n", " ")).strip()
    # Known extraction artifact: dates in the narrow "Date" column wrap mid-value
    # in the source table layout (e.g. the table cell for "2026-04-11" renders as
    # two lines, "2026-04-1" then "1"), and whitespace-collapsing above turns that
    # line break into a stray space: "2026-04-1 1". Detected via manual inspection
    # of parsed output against the PDF, not assumed -- fixed narrowly for this
    # exact pattern rather than a broad space-stripping rule that could corrupt
    # other fields.
    text = re.sub(r"(\d{4}-\d{2}-\d) (\d)\b", r"\1\2", text)
    return text


def _normalize_prose(text: str) -> str:
    """pdfplumber's page.extract_text() inserts a literal '\\n' at every
    rendered line, including mid-sentence line wraps (e.g. "...Mozzarella
    Shredded\\n250g), both sourced..."). _clean_cell (above) already
    collapses this inside table cells; prose section/preamble text needs
    the same treatment, or a downstream sentence splitter that treats
    '\\n' as a boundary (generation.py's _split_sentences does exactly
    this) silently snaps a single sentence into two fragments -- which is
    the direct cause of answers like "250g), both sourced from Valley
    Milk Producers..." showing up as if it were a standalone fact.
    Blank-line paragraph breaks (double newline) are preserved as such;
    only single mid-paragraph line wraps are collapsed to a space.
    """
    if not text:
        return text
    paragraphs = re.split(r"\n\s*\n", text)
    normalized = [re.sub(r"\s+", " ", p).strip() for p in paragraphs]
    return "\n\n".join(p for p in normalized if p)


def _find_heading_lines(page) -> list[tuple[float, str]]:
    r"""Detect true section headings using font size/weight, not text pattern-matching.

    First implementation used a regex like r"\d+\.\s+[A-Z]..." on the flattened text,
    which produced a false-positive split: a line-wrapped sentence inside "Finding 1"
    happened to start with "2. Per the Valley..." and got mistaken for section heading
    "2. Quality Hold & Discard Log" recurring. Numbered body text and numbered
    headings are indistinguishable in plain extracted text, but they ARE
    distinguishable by font: this report's real section headings are all
    Helvetica-Bold at 12pt (confirmed by inspecting page.chars directly), while body
    text is 9.5pt regular. Grouping words by font instead of by regex removes the
    false positive entirely rather than special-casing around it.
    """
    from collections import defaultdict

    words = page.extract_words(extra_attrs=["size", "fontname"])
    lines = defaultdict(list)
    for w in words:
        lines[round(w["top"])].append(w)

    headings = []
    for top, line_words in sorted(lines.items()):
        sizes = {round(w["size"], 1) for w in line_words}
        fonts = {w["fontname"] for w in line_words}
        if "Helvetica-Bold" in fonts and any(s >= 12 for s in sizes):
            text = " ".join(w["text"] for w in line_words)
            if re.match(r"^\d+\.\s", text):  # exclude the 17pt title, which has no leading number
                headings.append((top, text))
    return headings


def parse_audit_pdf(path: str | Path) -> list[Chunk]:
    path = Path(path)
    chunks: list[Chunk] = []

    with pdfplumber.open(str(path)) as pdf:
        for page_num, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            headings = _find_heading_lines(page)

            # Split the flattened text on the *exact* heading strings found via font
            # detection above -- this guarantees we only split on real headings.
            remaining = text
            preamble_text = text
            sections: list[tuple[str, str]] = []
            for heading_top, heading_text in headings:
                idx = remaining.find(heading_text)
                if idx == -1:
                    continue
                before, after = remaining[:idx], remaining[idx + len(heading_text):]
                if sections:
                    sections[-1] = (sections[-1][0], sections[-1][1] + before)
                else:
                    preamble_text = before
                sections.append((heading_text, ""))
                remaining = after
            if sections:
                sections[-1] = (sections[-1][0], sections[-1][1] + remaining)

            preamble_text = preamble_text.strip()
            if preamble_text:
                preamble_text = _normalize_prose(preamble_text)
                chunks.append(Chunk(
                    text=f"[{path.stem}] Page {page_num} Header\n\n{preamble_text}",
                    metadata={"source": path.name, "document_type": "audit_report",
                              "section": "Header", "page": page_num, "retailer": None, "supplier": None},
                ))
            for heading, body in sections:
                body = body.strip()
                if "Quality Hold & Discard Log" in heading:
                    continue  # handled row-by-row from the extracted table below
                if body:
                    body = _normalize_prose(body)
                    chunks.append(Chunk(
                        text=f"[{path.stem}] Page {page_num} Section: {heading}\n\n{body}",
                        metadata={"source": path.name, "document_type": "audit_report",
                                  "section": heading, "page": page_num, "retailer": None, "supplier": None},
                    ))

            # --- Table: one chunk per audit-log row ---
            tables = page.extract_tables()
            for table in tables:
                if not table or len(table) < 2:
                    continue
                header_row = [_clean_cell(c) for c in table[0]]
                if "SKU" not in header_row[0]:
                    continue  # not the audit log table
                for row in table[1:]:
                    cells = [_clean_cell(c) for c in row]
                    if len(cells) < 7 or not cells[0]:
                        continue
                    sku, product, date, duration, threshold, disposition, repeat = cells[:7]

                    artifact_flag = "fi " in disposition  # known ligature/arrow extraction quirk
                    lines = [
                        f"Quality Audit Finding — {product} ({sku}), {date}",
                        f"Excursion Duration: {duration}",
                        f"Threshold (per SOP-QA-014): {threshold}",
                        f"Disposition: {disposition}",
                        f"Repeat in Q2 2026: {repeat}",
                    ]
                    chunks.append(Chunk(
                        text=f"[{path.stem}] Page {page_num} Section: Quality Hold & Discard Log\n\n" + "\n".join(lines),
                        metadata={
                            "source": path.name, "document_type": "audit_report",
                            "section": "Quality Hold & Discard Log", "page": page_num,
                            "sku": sku, "date": date, "retailer": None, "supplier": None,
                            "extraction_artifact_suspected": artifact_flag,
                        },
                    ))
    return chunks

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    pdf_path = PROJECT_ROOT / "data" / "raw" / "quality_audit_report_q2_2026.pdf"

    chunks = parse_audit_pdf(pdf_path)

    print(f"Parsed {len(chunks)} chunks from audit PDF\n")

    for c in chunks:
        flag = (
            " [ARTIFACT SUSPECTED]"
            if c.metadata.get("extraction_artifact_suspected")
            else ""
        )

        print(f"--- [{c.metadata['section']}]{flag} ---")
        print(c.text)
        print()


