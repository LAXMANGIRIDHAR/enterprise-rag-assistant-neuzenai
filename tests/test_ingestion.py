import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "ingestion"))

from csv_parser import parse_product_catalog
from docx_parser import DOC_TYPE_MAP, parse_docx
from pdf_parser import parse_audit_pdf

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"


def test_csv_parser_produces_one_chunk_per_row():
    chunks = parse_product_catalog(DATA_DIR / "product_catalog.csv")
    assert len(chunks) == 10  # verified row count of the real corpus
    skus = {c.metadata["sku"] for c in chunks}
    assert "DF-1001" in skus and "VM-2090" in skus


def test_csv_parser_preserves_typed_fields_for_guardrail_use():
    chunks = parse_product_catalog(DATA_DIR / "product_catalog.csv")
    df1001 = next(c for c in chunks if c.metadata["sku"] == "DF-1001")
    assert df1001.metadata["raw_fields"]["storage_temp_max_c"] == "4"


def test_docx_parser_keeps_heading_and_table_together():
    chunks = parse_docx(DATA_DIR / "supplier_contract_dairyfresh.docx")
    pricing = [c for c in chunks if "Pricing" in c.metadata["section"]]
    assert len(pricing) == 1, "Pricing section should be a single chunk, not split from its table"
    assert "TABLE" in pricing[0].text
    assert "Tier" in pricing[0].text


def test_docx_parser_extracts_document_id():
    chunks = parse_docx(DATA_DIR / "cold_chain_quality_sop.docx")
    assert chunks[0].metadata["document_id"] == "SOP-QA-014 (Rev. 6)"


def test_pdf_parser_uses_font_based_headings_not_regex():
    """Regression test for the false-positive heading bug found during development
    (see pdf_parser.py docstring): a numbered reference inside body text must NOT
    be mistaken for a section heading."""
    chunks = parse_audit_pdf(DATA_DIR / "quality_audit_report_q2_2026.pdf")
    sections = {c.metadata["section"] for c in chunks}
    assert "Findings & Recommendations" not in "".join(sections) or \
           any("Findings" in s for s in sections)
    findings_chunks = [c for c in chunks if "Findings" in c.metadata.get("section", "")]
    assert len(findings_chunks) == 1, "Findings section should not be split by a false-positive heading match"
    assert "Per the Valley" in findings_chunks[0].text and "Milk Producers" in findings_chunks[0].text, \
        "The false-positive-prone sentence should still be INSIDE the Findings section, not split into its own chunk"


def test_pdf_parser_dates_are_not_corrupted_by_cell_wrapping():
    """Regression test for the date line-wrap bug found during development."""
    chunks = parse_audit_pdf(DATA_DIR / "quality_audit_report_q2_2026.pdf")
    audit_rows = [c for c in chunks if c.metadata["section"] == "Quality Hold & Discard Log"]
    dates = [c.metadata["date"] for c in audit_rows]
    for d in dates:
        assert " " not in d, f"Date '{d}' still contains a stray space from cell-wrap corruption"
        assert len(d) == 10, f"Date '{d}' is not a clean YYYY-MM-DD string"


def test_all_docx_files_parse_without_error():
    for fname in DOC_TYPE_MAP:
        chunks = parse_docx(DATA_DIR / fname)
        assert len(chunks) > 0, f"{fname} produced zero chunks"


if __name__ == "__main__":
    test_csv_parser_produces_one_chunk_per_row()
    test_csv_parser_preserves_typed_fields_for_guardrail_use()
    test_docx_parser_keeps_heading_and_table_together()
    test_docx_parser_extracts_document_id()
    test_pdf_parser_uses_font_based_headings_not_regex()
    test_pdf_parser_dates_are_not_corrupted_by_cell_wrapping()
    test_all_docx_files_parse_without_error()
    print("All ingestion tests passed.")
