"""
CSV ingestion for the product catalog.

Design decision: one row = one chunk, rendered as a labeled key:value block rather
than left as a raw CSV row. A raw row like "DF-1001,Whole Milk 1L,Milk,12x1L,10,..."
is nearly unreadable to a dense embedding model and to BM25 alike -- field names
carry most of the retrievable signal ("storage temp", "max time above threshold").
Rendering each row as text with explicit field labels lets both retrieval paths
actually match on "temperature threshold for whole milk" style queries.

We do NOT chunk the whole CSV as one blob, and we do NOT split a single row across
multiple chunks -- a lookup question about DF-1001 needs every field for that SKU
in one retrievable unit, or answers like "max temp AND max time above threshold"
(a single-hop but two-field question) become a retrieval problem instead of a
generation problem.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Chunk:
    text: str
    metadata: dict = field(default_factory=dict)


# Human-readable labels for catalog fields -- used both for the rendered chunk text
# and to build a lookup index of sku -> raw field values for numeric guardrail checks.
FIELD_LABELS = {
    "sku": "SKU",
    "product_name": "Product",
    "category": "Category",
    "pack_size": "Pack size",
    "shelf_life_days": "Shelf life (days)",
    "storage_temp_min_c": "Storage temperature min (C)",
    "storage_temp_max_c": "Storage temperature max (C)",
    "max_time_above_threshold_hours": "Max time above threshold (hours)",
    "fefo_required": "FEFO required",
    "primary_supplier": "Primary supplier",
}


def parse_product_catalog(path: str | Path) -> list[Chunk]:
    path = Path(path)
    chunks: list[Chunk] = []

    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            lines = [f"Product Catalog Entry — {row['product_name']} ({row['sku']})"]
            for key, label in FIELD_LABELS.items():
                if key in ("sku", "product_name"):
                    continue
                lines.append(f"{label}: {row[key]}")
            text = "\n".join(lines)

            chunks.append(
                Chunk(
                    text=text,
                    metadata={
                        "source": path.name,
                        "document_type": "product_catalog",
                        "section": "Product Catalog Entry",
                        "sku": row["sku"],
                        "product_name": row["product_name"],
                        "supplier": row["primary_supplier"],
                        "page": None,
                        # raw fields kept for the numeric guardrail layer, which needs
                        # the actual typed value, not the rendered text
                        "raw_fields": {
                            k: row[k] for k in FIELD_LABELS if k not in ("sku", "product_name")
                        },
                    },
                )
            )
    return chunks

if __name__ == "__main__":
    PROJECT_ROOT = Path(__file__).resolve().parents[2]
    csv_path = PROJECT_ROOT / "data" / "raw" / "product_catalog.csv"

    chunks = parse_product_catalog(csv_path)

    print(f"Parsed {len(chunks)} product catalog chunks\n")

    if chunks:
        print(chunks[0].text)
        print()
        print(chunks[0].metadata)
