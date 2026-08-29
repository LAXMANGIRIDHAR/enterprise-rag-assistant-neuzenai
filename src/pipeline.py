"""
End-to-end RAG pipeline for the NeuZenAI RAG Assistant.

Architecture
------------

                ┌─────────────────┐
                │      Query      │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │ Query Classifier│
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │ Metadata Filter │
                └────────┬────────┘
                         │
                         ▼
        ┌───────────────────────────────────┐
        │ Hybrid Retrieval                  │
        │                                   │
        │ Dense / TF-IDF + BM25 + RRF       │
        └────────────────┬──────────────────┘
                         │
                         ▼
                ┌─────────────────┐
                │    Reranking    │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │ Evidence Select │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │ Injection Scan  │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │    Generation   │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │ Numeric Verify  │
                └────────┬────────┘
                         │
                         ▼
                ┌─────────────────┐
                │ PipelineResponse│
                └─────────────────┘


Offline sandbox
---------------
TF-IDF
+
BM25
+
RRF
+
ExactMatchBoostReranker
+
TemplateLLMClient

Production targets
------------------
BGE embeddings
BGE cross-encoder
OpenAI / Anthropic
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


# ============================================================================
# IMPORTS
# ============================================================================

from src.ingestion.csv_parser import (
    parse_product_catalog,
)

from src.ingestion.docx_parser import (
    parse_docx,
    DOC_TYPE_MAP,
)

from src.ingestion.pdf_parser import (
    parse_audit_pdf,
)

from src.config import (
    build_embedder,
    build_llm_client,
    build_reranker,
    load_config,
)

from src.generation import (
    LLMClient,
    RetrievedEvidence,
    TemplateLLMClient,
    generate_answer,
)

from src.guardrails import (
    schema_aware_catalog_check,
    scan_for_injection,
    verify_numeric_claims,
)

from src.retrieval import (
    BM25Index,
    DenseIndex,
    HybridRetriever,
    Reranker,
)

from src.router import (
    classify_query,
    decompose_query,
)


# ============================================================================
# PATHS
# ============================================================================

PROJECT_ROOT = Path(
    __file__
).resolve().parent.parent

DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
)

DEFAULT_CONFIG_PATH = (
    PROJECT_ROOT
    / "config.yaml"
)


# ============================================================================
# RESPONSE
# ============================================================================

@dataclass
class PipelineResponse:

    query: str

    answer: str

    citations: list[str] = field(
        default_factory=list
    )

    category: str = ""

    abstained: bool = False

    abstain_reason: str | None = None

    injection_flags: list[dict] = field(
        default_factory=list
    )

    numeric_check_passed: bool = True

    unsupported_numeric_claims: list[str] = field(
        default_factory=list
    )

    retrieved_sources: list[str] = field(
        default_factory=list
    )


# ============================================================================
# PIPELINE
# ============================================================================

class RagPipeline:

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        reranker: Reranker | None = None,
        use_bm25: bool | None = None,
        k: int | None = None,
        config_path: str | Path | None = None,
    ):

        # =================================================================
        # CONFIGURATION
        # =================================================================

        self.config_path = (
            Path(config_path).resolve()
            if config_path
            else DEFAULT_CONFIG_PATH
        )

        self.config = load_config(
            self.config_path
        )

        retrieval_config = self.config.get(
            "retrieval",
            {},
        )

        configured_top_k = retrieval_config.get(
            "top_k",
            6,
        )

        configured_use_bm25 = retrieval_config.get(
            "use_bm25",
            True,
        )

        configured_candidate_pool = (
            retrieval_config.get(
                "candidate_pool_size",
                20,
            )
        )

        self.k = (
            configured_top_k
            if k is None
            else k
        )

        self.use_bm25 = (
            configured_use_bm25
            if use_bm25 is None
            else use_bm25
        )

        self.candidate_pool_size = max(
            configured_candidate_pool,
            self.k,
            12,
        )

        # =================================================================
        # PROVIDERS
        # =================================================================

        self.llm_client = (
            llm_client
            if llm_client is not None
            else build_llm_client(
                self.config
            )
        )

        self.reranker = (
            reranker
            if reranker is not None
            else build_reranker(
                self.config
            )
        )

        # =================================================================
        # CORPUS
        # =================================================================

        self.chunks = self._build_corpus()

        # =================================================================
        # INDEXES
        # =================================================================

        self._build_indices()

    # =========================================================================
    # CORPUS
    # =========================================================================

    def _build_corpus(self):

        chunks = []

        # -----------------------------------------------------------------
        # Product catalog
        # -----------------------------------------------------------------

        catalog_path = (
            DATA_DIR
            / "product_catalog.csv"
        )

        if catalog_path.exists():

            chunks.extend(
                parse_product_catalog(
                    catalog_path
                )
            )

        # -----------------------------------------------------------------
        # DOCX corpus
        # -----------------------------------------------------------------

        for filename in DOC_TYPE_MAP:

            path = (
                DATA_DIR
                / filename
            )

            if not path.exists():
                continue

            chunks.extend(
                parse_docx(
                    path
                )
            )

        # -----------------------------------------------------------------
        # Audit PDF
        # -----------------------------------------------------------------

        audit_path = (
            DATA_DIR
            / "quality_audit_report_q2_2026.pdf"
        )

        if audit_path.exists():

            chunks.extend(
                parse_audit_pdf(
                    audit_path
                )
            )

        return chunks

    # =========================================================================
    # INDEXES
    # =========================================================================

    def _build_indices(self):

        texts = [
            chunk.text
            for chunk in self.chunks
        ]

        embedder = build_embedder(
            self.config
        )

        self.dense_index = DenseIndex(
            embedder
        )

        self.dense_index.build(
            texts
        )

        self.bm25_index = BM25Index()

        self.bm25_index.build(
            texts
        )

        self.chunk_metadata = [
            chunk.metadata
            for chunk in self.chunks
        ]

        self.hybrid = HybridRetriever(
            self.dense_index,
            self.bm25_index,
            chunk_metadata=self.chunk_metadata,
        )

    # =========================================================================
    # SAFE METADATA FILTER
    # =========================================================================

    @staticmethod
    def _safe_metadata_filter(
        analysis: Any,
    ) -> dict[str, Any] | None:

        filters: dict[str, Any] = {}

        category = getattr(
            analysis,
            "category",
            "",
        )

        retailers = getattr(
            analysis,
            "retailers",
            None,
        )

        skus = getattr(
            analysis,
            "skus",
            None,
        )

        # -----------------------------------------------------------------
        # Retailer filtering
        # -----------------------------------------------------------------

        if (
            retailers
            and category in {
                "lookup",
                "comparison",
            }
        ):

            filters["retailer"] = retailers

        # -----------------------------------------------------------------
        # SKU filtering
        # -----------------------------------------------------------------

        if (
            skus
            and category == "lookup"
        ):

            filters["sku"] = skus

        return (
            filters
            if filters
            else None
        )

    # =========================================================================
    # QUERY TYPE HELPERS
    # =========================================================================

    @staticmethod
    def _is_structured_query(
        query: str,
        analysis: Any,
    ) -> bool:

        q = query.lower()

        structured_terms = {
            "price",
            "cost",
            "temperature",
            "temp",
            "maximum",
            "minimum",
            "max",
            "min",
            "shelf life",
            "sku",
            "pack size",
            "supplier",
            "quantity",
            "units",
            "hours",
            "duration",
            "threshold",
        }

        return (
            any(
                term in q
                for term in structured_terms
            )
            or getattr(
                analysis,
                "category",
                "",
            )
            == "tabular"
        )

    # =========================================================================
    # EVIDENCE DIVERSITY
    # =========================================================================

    def _select_evidence(
        self,
        ranked_indices: list[int],
        scores: dict[int, float],
        analysis: Any,
        query: str,
    ) -> list[int]:

        """
        Select final evidence.

        Important improvements:
        - structured queries get more candidate evidence
        - comparison queries preserve retailer diversity
        - duplicate chunks from the same source are limited
        - highly ranked evidence is preferred
        """

        category = getattr(
            analysis,
            "category",
            "",
        )

        structured = self._is_structured_query(
            query,
            analysis,
        )

        selected: list[int] = []

        source_counts: dict[str, int] = {}

        # Structured questions benefit from more evidence because the exact
        # answer may be in a CSV field while related evidence comes from an
        # SOP or audit.
        max_per_source = 3 if structured else 2

        if category == "comparison":
            max_per_source = 3

        # -----------------------------------------------------------------
        # First pass
        # -----------------------------------------------------------------

        for idx in ranked_indices:

            source = self.chunks[
                idx
            ].metadata.get(
                "source",
                "unknown",
            )

            count = source_counts.get(
                source,
                0,
            )

            if count >= max_per_source:
                continue

            selected.append(idx)

            source_counts[
                source
            ] = count + 1

            if len(selected) >= self.k:
                break

        # -----------------------------------------------------------------
        # Second pass
        # -----------------------------------------------------------------

        if len(selected) < self.k:

            for idx in ranked_indices:

                if idx in selected:
                    continue

                selected.append(idx)

                if len(selected) >= self.k:
                    break

        return selected

    # =========================================================================
    # ANSWER
    # =========================================================================

    def answer(
        self,
        query: str,
        metadata_filter: dict[
            str,
            Any,
        ]
        | None = None,
    ) -> PipelineResponse:

        # =================================================================
        # 1. QUERY ROUTING
        # =================================================================

        analysis = classify_query(
            query
        )

        category = getattr(
            analysis,
            "category",
            "lookup",
        )

        # -----------------------------------------------------------------
        # Decompose only questions that actually need decomposition.
        # -----------------------------------------------------------------

        if category in {
            "comparison",
            "synthesis",
        }:

            sub_queries = decompose_query(
                analysis
            )

            if not sub_queries:
                sub_queries = [query]

        else:

            sub_queries = [query]

        # =================================================================
        # 2. PRE-RETRIEVAL SCHEMA GUARDRAIL
        # =================================================================

        schema_reason = (
            schema_aware_catalog_check(
                query
            )
        )

        if schema_reason:

            return PipelineResponse(
                query=query,
                answer=(
                    TemplateLLMClient
                    .ABSTAIN_TEXT
                ),
                category=category,
                abstained=True,
                abstain_reason=schema_reason,
            )

        # =================================================================
        # 3. METADATA FILTER
        # =================================================================

        effective_filter = (
            metadata_filter
            if metadata_filter is not None
            else self._safe_metadata_filter(
                analysis
            )
        )

        # =================================================================
        # 4. RETRIEVAL
        # =================================================================

        candidate_scores: dict[
            int,
            float,
        ] = {}

        # Structured questions use a wider pool.
        structured_query = (
            self._is_structured_query(
                query,
                analysis,
            )
        )

        search_k = (
            max(
                self.candidate_pool_size,
                20,
            )
            if structured_query
            else self.candidate_pool_size
        )

        for sub_query in sub_queries:

            candidates = self.hybrid.search(
                sub_query,
                k=search_k,
                use_bm25=self.use_bm25,
                metadata_filter=effective_filter,
            )

            if not candidates:
                continue

            # -------------------------------------------------------------
            # Reranking
            # -------------------------------------------------------------

            reranked = self.reranker.rerank(
                sub_query,
                candidates,
                [
                    chunk.text
                    for chunk
                    in self.chunks
                ],
            )

            # -------------------------------------------------------------
            # Merge candidates
            # -------------------------------------------------------------

            for result in reranked:

                current = candidate_scores.get(
                    result.chunk_idx,
                    float("-inf"),
                )

                if result.score > current:

                    candidate_scores[
                        result.chunk_idx
                    ] = result.score

        # =================================================================
        # 5. NO RETRIEVAL
        # =================================================================

        if not candidate_scores:

            return PipelineResponse(
                query=query,
                answer=(
                    TemplateLLMClient
                    .ABSTAIN_TEXT
                ),
                category=category,
                abstained=True,
                abstain_reason=(
                    "No relevant evidence "
                    "was retrieved."
                ),
            )

        # =================================================================
        # 6. RANK
        # =================================================================

        ranked_indices = sorted(
            candidate_scores,
            key=lambda idx: (
                -candidate_scores[idx]
            ),
        )

        # =================================================================
        # 7. EVIDENCE SELECTION
        # =================================================================

        top_indices = self._select_evidence(
            ranked_indices,
            candidate_scores,
            analysis,
            query,
        )

        evidence_chunks = [
            self.chunks[idx]
            for idx in top_indices
        ]

        # =================================================================
        # 8. INJECTION SCAN
        # =================================================================

        injection_flags = []

        for chunk in evidence_chunks:

            scan_result = scan_for_injection(
                chunk.text
            )

            if scan_result.flagged:

                injection_flags.append(
                    {
                        "source": chunk.metadata.get(
                            "source",
                            "Unknown",
                        ),
                        "snippets": (
                            scan_result
                            .matched_snippets
                        ),
                    }
                )

        # =================================================================
        # 9. CONVERT TO GENERATION EVIDENCE
        # =================================================================

        evidence: list[
            RetrievedEvidence
        ] = []

        for chunk in evidence_chunks:

            evidence.append(
                RetrievedEvidence(
                    text=chunk.text,
                    source=chunk.metadata.get(
                        "source",
                        "Unknown",
                    ),
                    section=chunk.metadata.get(
                        "section"
                    ),
                    page=chunk.metadata.get(
                        "page"
                    ),
                )
            )

        # =================================================================
        # 10. GENERATION
        # =================================================================

        generation_result = generate_answer(
            query,
            evidence,
            self.llm_client,
        )

        # =================================================================
        # 11. NUMERIC VERIFICATION
        # =================================================================

        numeric_result = (
            verify_numeric_claims(
                generation_result.answer,
                [
                    item.text
                    for item in evidence
                ],
            )
        )

        # =================================================================
        # 12. ABSTENTION
        # =================================================================

        abstained = (
            generation_result.answer.strip()
            == TemplateLLMClient.ABSTAIN_TEXT
        )

        # =================================================================
        # 13. RESPONSE
        # =================================================================

        return PipelineResponse(
            query=query,
            answer=generation_result.answer,
            citations=generation_result.citations,
            category=category,
            abstained=abstained,
            abstain_reason=(
                "The requested information "
                "could not be supported by "
                "the retrieved evidence."
                if abstained
                else None
            ),
            injection_flags=injection_flags,
            numeric_check_passed=(
                numeric_result.all_supported
            ),
            unsupported_numeric_claims=(
                numeric_result.unsupported_claims
            ),
            retrieved_sources=list(
                dict.fromkeys(
                    chunk.metadata.get(
                        "source",
                        "Unknown",
                    )
                    for chunk in evidence_chunks
                )
            ),
        )


# ============================================================================
# CLI
# ============================================================================

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description=(
            "NeuZenAI offline RAG pipeline"
        )
    )

    parser.add_argument(
        "question",
        nargs="?",
    )

    parser.add_argument(
        "--config",
        default=None,
    )

    args = parser.parse_args()

    pipeline = RagPipeline(
        config_path=args.config
    )

    demo_questions = [

        "What is the maximum storage temperature for Whole Milk 1L?",

        "What is the wholesale price of Greek Yogurt 500g?",

        (
            "Does the Valley Milk Producers contract "
            "trigger corrective action based on "
            "Q2 audit findings?"
        ),

        (
            "Compare FreshMart and MetroMart "
            "returns policies."
        ),

        (
            "Which SKU had the longest temperature "
            "excursion recorded in Q2 2026?"
        ),
    ]

    questions = (
        [args.question]
        if args.question
        else demo_questions
    )

    for question in questions:

        response = pipeline.answer(
            question
        )

        print(
            "\n"
            + "=" * 80
        )

        print(
            f"Q: {response.query}"
        )

        print(
            f"Category: {response.category}"
        )

        print(
            f"Abstained: {response.abstained}"
        )

        print(
            f"Numeric OK: "
            f"{response.numeric_check_passed}"
        )

        print(
            f"Injection flags: "
            f"{len(response.injection_flags)}"
        )

        print(
            "\nA:"
        )

        print(
            response.answer
        )

        print(
            "\nSources:"
        )

        for source in response.retrieved_sources:

            print(
                f"  - {source}"
            )

        if response.unsupported_numeric_claims:

            print(
                "\nUnsupported numeric claims:"
            )

            for claim in (
                response.unsupported_numeric_claims
            ):

                print(
                    f"  - {claim}"
                )