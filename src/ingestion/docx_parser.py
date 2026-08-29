"""
DOCX ingestion for contracts, the SOP, and retailer agreements.

Design decision: chunk by (Heading 1) section, keeping any table that appears
immediately after a heading attached to that same section's chunk rather than
split into a separate table-only chunk.

Why this matters for THIS corpus specifically: the SOP's disposition table sits
directly under "2. Temperature Thresholds & Time-Above-Threshold Policy", and the
pricing-tier tables sit directly under "3. Pricing Tiers" in both supplier
contracts. A fixed-size chunker (e.g. 500 tokens) would very likely split a
heading from its table, or merge two unrelated sections together, and a
table-only or heading-only chunk loses the context that makes it answerable
("Tier 2 = 4%" means nothing without the "at 30,000 units DairyFresh" framing
above it). Keeping heading + prose + table as one unit means a single retrieved
chunk is self-contained enough to answer the question it was retrieved for.

We verified this document set actually uses real Word "Heading 1" styles (not
manually bolded text pretending to be a heading) -- confirmed by inspecting
paragraph.style.name across all 5 docx files before writing this parser, so
splitting on heading style is a reliable signal here, not a guess.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import docx
from docx.document import Document as DocxDocument


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)


# Per-document-type metadata, since retailer/supplier are needed for metadata
# filtering (e.g. "compare FreshMart vs MetroMart" should filter to just those two).
DOC_TYPE_MAP = {
    "cold_chain_quality_sop.docx": {"document_type": "sop", "retailer": None, "supplier": None},
    "supplier_contract_dairyfresh.docx": {"document_type": "supplier_contract", "retailer": None, "supplier": "DairyFresh Cooperative"},
    "supplier_contract_valleymilk.docx": {"document_type": "supplier_contract", "retailer": None, "supplier": "Valley Milk Producers"},
    "retailer_agreement_freshmart.docx": {"document_type": "retailer_agreement", "retailer": "FreshMart", "supplier": None},
    "retailer_agreement_metromart.docx": {"document_type": "retailer_agreement", "retailer": "MetroMart", "supplier": None},
    "warehouse_logistics_manual.docx": {"document_type": "warehouse_manual", "retailer": None, "supplier": None},
}


def _table_to_text(table) -> str:
    rows = []
    for row in table.rows:
        cells = [c.text.strip().replace("\n", " ") for c in row.cells]
        rows.append(" | ".join(cells))
    return "\n".join(rows)


def _iter_block_items(doc: DocxDocument):
    """Yield paragraphs and tables in the order they actually appear in the document.

    python-docx's .paragraphs and .tables are two separate flat lists with no
    positional relationship -- naively concatenating them would detach every table
    from the heading it belongs to. Walking the underlying XML body preserves
    true document order, which is what "keep heading + table together" depends on.
    """
    from docx.oxml.table import CT_Tbl
    from docx.oxml.text.paragraph import CT_P
    from docx.table import Table
    from docx.text.paragraph import Paragraph

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def parse_docx(path: str | Path) -> list[Chunk]:
    path = Path(path)
    doc = docx.Document(str(path))
    doc_meta = DOC_TYPE_MAP.get(path.name, {"document_type": "unknown", "retailer": None, "supplier": None})

    # Pull document ID (e.g. "SOP-QA-014", "CTR-SUP-2024-011") from the metadata
    # line near the top -- useful as a citation anchor and for exact-ID BM25 matches.
    doc_id = None
    for p in doc.paragraphs[:5]:
        if "Document ID:" in p.text:
            doc_id = p.text.split("Document ID:")[1].split("|")[0].strip()
            break

    chunks: list[Chunk] = []
    current_heading = "Preamble"
    current_lines: list[str] = []

    def flush():
        text = "\n".join(l for l in current_lines if l.strip())
        if text.strip():
            chunks.append(
                Chunk(
                    text=f"[{path.stem}] Section: {current_heading}\n\n{text}",
                    metadata={
                        "source": path.name,
                        "document_id": doc_id,
                        "section": current_heading,
                        "page": None,
                        **doc_meta,
                    },
                )
            )

    for block in _iter_block_items(doc):
        if hasattr(block, "text"):  # Paragraph
            if block.style.name.startswith("Heading"):
                flush()
                current_heading = block.text.strip()
                current_lines = []
            elif block.text.strip():
                current_lines.append(block.text.strip())
        else:  # Table -- stays attached to the section currently being built
            current_lines.append("\n[TABLE]\n" + _table_to_text(block))

    flush()
    return chunks

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    DATA_DIR = PROJECT_ROOT / "data" / "raw"

    for fname in DOC_TYPE_MAP:
        chunks = parse_docx(DATA_DIR / fname)

        print(f"=== {fname}: {len(chunks)} chunks ===")

        for c in chunks:
            print(f"  [{c.metadata['section']}] {len(c.text)} chars")

        print()

    chunks = parse_docx(
        DATA_DIR / "supplier_contract_dairyfresh.docx"
    )

    pricing_chunks = [
        c for c in chunks
        if "Pricing" in c.metadata["section"]
    ]

    if pricing_chunks:
        pricing_chunk = pricing_chunks[0]

        print("--- Sample: Pricing Tiers chunk (heading + table together) ---")
        print(pricing_chunk.text)
        print(pricing_chunk.metadata)

