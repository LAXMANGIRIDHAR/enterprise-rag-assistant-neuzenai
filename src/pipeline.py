"""
End-to-end pipeline: wires ingestion (offline, one-time) -> router -> hybrid
retrieval -> evidence guardrail -> generation -> post-generation guardrail.

This is the single place that assembles all the other modules; every other file
in src/ is independently testable without importing this one.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "ingestion"))

from csv_parser import parse_product_catalog
from docx_parser import parse_docx, DOC_TYPE_MAP
from generation import (LLMClient, RetrievedEvidence, TemplateLLMClient,
                         generate_answer)
from guardrails import (schema_aware_catalog_check, scan_for_injection,
                         verify_numeric_claims)
from pdf_parser import parse_audit_pdf
from retrieval import (BM25Index, DenseIndex, HybridRetriever, IdentityReranker,
                        Reranker, TfidfEmbedder)
from router import classify_query, decompose_query

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"


@dataclass
class PipelineResponse:
    query: str
    answer: str
    citations: list[str] = field(default_factory=list)
    category: str = ""
    abstained: bool = False
    abstain_reason: str | None = None
    injection_flags: list[dict] = field(default_factory=list)
    numeric_check_passed: bool = True
    unsupported_numeric_claims: list[str] = field(default_factory=list)
    retrieved_sources: list[str] = field(default_factory=list)


class RagPipeline:
    def __init__(self, llm_client: LLMClient | None = None, reranker: Reranker | None = None,
                 use_bm25: bool = True, k: int = 5):
        self.llm_client = llm_client or TemplateLLMClient()
        self.reranker = reranker or IdentityReranker()
        self.use_bm25 = use_bm25
        self.k = k
        self.chunks = self._build_corpus()
        self._build_indices()

    def _build_corpus(self):
        chunks = []
        chunks += parse_product_catalog(DATA_DIR / "product_catalog.csv")
        for fname in DOC_TYPE_MAP:
            chunks += parse_docx(DATA_DIR / fname)
        chunks += parse_audit_pdf(DATA_DIR / "quality_audit_report_q2_2026.pdf")
        return chunks

    def _build_indices(self):
        texts = [c.text for c in self.chunks]
        self.dense_index = DenseIndex(TfidfEmbedder())
        self.dense_index.build(texts)
        self.bm25_index = BM25Index()
        self.bm25_index.build(texts)
        self.hybrid = HybridRetriever(self.dense_index, self.bm25_index)

    def answer(self, query: str) -> PipelineResponse:
        # 1. Route
        analysis = classify_query(query)
        sub_queries = decompose_query(analysis) if analysis.category in ("comparison", "synthesis") else [query]

        # 2. Pre-retrieval guardrail: deterministic schema check (catches Q16-style questions cheaply)
        schema_reason = schema_aware_catalog_check(query)
        if schema_reason:
            return PipelineResponse(
                query=query, answer=TemplateLLMClient.ABSTAIN_TEXT, category=analysis.category,
                abstained=True, abstain_reason=schema_reason,
            )

        # 3. Retrieve (per sub-query, then merge/dedupe by chunk index)
        seen_idx = {}
        for sq in sub_queries:
            candidates = self.hybrid.search(sq, k=max(self.k, 10), use_bm25=self.use_bm25)
            reranked = self.reranker.rerank(sq, candidates, [c.text for c in self.chunks])
            for sc in reranked:
                if sc.chunk_idx not in seen_idx or sc.score > seen_idx[sc.chunk_idx]:
                    seen_idx[sc.chunk_idx] = sc.score
        top_indices = sorted(seen_idx, key=lambda i: -seen_idx[i])[: self.k]
        evidence_chunks = [self.chunks[i] for i in top_indices]

        # 4. Injection scan on retrieved content (logged, not silently stripped -- see guardrails.py)
        injection_flags = []
        for c in evidence_chunks:
            result = scan_for_injection(c.text)
            if result.flagged:
                injection_flags.append({"source": c.metadata["source"], "snippets": result.matched_snippets})

        evidence = [
            RetrievedEvidence(text=c.text, source=c.metadata["source"],
                               section=c.metadata.get("section"), page=c.metadata.get("page"))
            for c in evidence_chunks
        ]

        # 5. Generate
        gen_result = generate_answer(query, evidence, self.llm_client)

        # 6. Post-generation guardrail: numeric claim verification
        numeric_check = verify_numeric_claims(gen_result.answer, [e.text for e in evidence])

        abstained = gen_result.answer.strip() == TemplateLLMClient.ABSTAIN_TEXT

        return PipelineResponse(
            query=query, answer=gen_result.answer, citations=gen_result.citations,
            category=analysis.category, abstained=abstained,
            injection_flags=injection_flags,
            numeric_check_passed=numeric_check.all_supported,
            unsupported_numeric_claims=numeric_check.unsupported_claims,
            retrieved_sources=[c.metadata["source"] for c in evidence_chunks],
        )


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="NeuZenAI RAG pipeline (CLI). "
                                      "Uses TemplateLLMClient by default (sandbox stand-in, see generation.py) "
                                      "-- swap in AnthropicLLMClient/OpenAILLMClient for real answers.")
    parser.add_argument("question", nargs="?", help="Question to ask. Omit to run a demo set.")
    args = parser.parse_args()

    pipeline = RagPipeline()

    demo_questions = [
        "What is the maximum storage temperature for Whole Milk 1L?",
        "What is the wholesale price of Greek Yogurt 500g?",
        "Does the Valley Milk Producers contract trigger corrective action based on Q2 audit findings?",
    ]

    for q in ([args.question] if args.question else demo_questions):
        resp = pipeline.answer(q)
        print(f"\nQ: {resp.query}")
        print(f"[category={resp.category} abstained={resp.abstained} "
              f"numeric_ok={resp.numeric_check_passed} injection_flags={len(resp.injection_flags)}]")
        print(f"A: {resp.answer}")
        if resp.citations:
            print(f"Citations: {resp.citations}")
