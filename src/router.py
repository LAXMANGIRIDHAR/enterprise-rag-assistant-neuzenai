"""
Query understanding: classification, entity extraction, and decomposition.

Heuristic-first, not LLM-first (per the evaluation-driven decision made earlier):
this corpus has strong, cheap lexical signals for query type (SKU codes, retailer/
supplier names, comparison language), so paying LLM latency+cost to classify every
query is spending a resource on a decision that's usually already obvious from
surface features. An LLM fallback exists for genuinely ambiguous queries, wired
through the same LLMClient Protocol used by generation.py so it's one interface,
not two.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

RETAILERS = ["FreshMart", "MetroMart"]
SUPPLIERS = ["DairyFresh Cooperative", "DairyFresh", "Valley Milk Producers", "Valley Milk"]
SKU_RE = re.compile(r"\b(?:DF|VM)-\d{3,4}\b")
DOC_ID_RE = re.compile(r"\b(?:SOP-QA|CTR-SUP)-[\w-]+\b", re.IGNORECASE)

COMPARISON_SIGNALS = [" vs ", " versus ", "compare", "difference between", "better", "which supplier",
                       "which retailer", "which of"]
CONFLICT_SIGNALS = ["conflict", "contradict", "inconsistent", "standard policy", "override"]
TABULAR_SIGNALS = ["how many", "how much", "percentage", "%", "hours", "days", "temperature",
                    "discount", "penalty", "cap", "tier", "price", "cost", "longest", "shortest",
                    "most", "least"]
SYNTHESIS_SIGNALS = ["trigger", "based on", "does the", "should", "eligible for", "combining",
                      "given that", "in light of"]


@dataclass
class QueryAnalysis:
    query: str
    category: str                  # lookup | comparison | conflict | tabular | synthesis
    confidence: str                # "heuristic" | "llm_fallback"
    skus: list[str] = field(default_factory=list)
    retailers: list[str] = field(default_factory=list)
    suppliers: list[str] = field(default_factory=list)
    doc_ids: list[str] = field(default_factory=list)
    sub_queries: list[str] = field(default_factory=list)


def _extract_entities(query: str) -> dict:
    return {
        "skus": SKU_RE.findall(query),
        "retailers": [r for r in RETAILERS if r.lower() in query.lower()],
        "suppliers": sorted({s for s in SUPPLIERS if s.lower() in query.lower()}, key=len, reverse=True)[:1]
                     or [s for s in SUPPLIERS if s.lower() in query.lower()],
        "doc_ids": DOC_ID_RE.findall(query),
    }


def _classify_heuristic(query: str, entities: dict) -> str | None:
    q_lower = query.lower()

    # Conflict detection takes priority: it's a specific, high-value category
    # even though its lexical signals overlap with comparison.
    if any(sig in q_lower for sig in CONFLICT_SIGNALS):
        return "conflict"

    if any(sig in q_lower for sig in COMPARISON_SIGNALS) and (
        len(entities["retailers"]) >= 2 or len(entities["suppliers"]) >= 1 and "which" in q_lower
    ):
        return "comparison"

    # Multiple distinct entity types (e.g. a SKU + a policy reference, or a
    # supplier + an audit reference) is the strongest lexical signal for a
    # question that needs more than one document.
    entity_type_count = sum(bool(v) for v in entities.values())
    if entity_type_count >= 2 or any(sig in q_lower for sig in SYNTHESIS_SIGNALS):
        return "synthesis"

    if any(sig in q_lower for sig in TABULAR_SIGNALS):
        return "tabular"

    if entities["skus"] or entities["retailers"] or entities["suppliers"] or entities["doc_ids"]:
        return "lookup"

    return None  # ambiguous -- caller should fall back to LLM classification


def classify_query(query: str, llm_fallback=None) -> QueryAnalysis:
    """llm_fallback: optional callable(query) -> str, used only when the heuristic
    can't confidently classify. Kept as an injected callable (not a hardcoded LLM
    client import) so this module has zero dependency on generation.py or any
    specific provider -- it's testable in complete isolation, which is exactly
    why this file has no LLM calls in its own test suite."""
    entities = _extract_entities(query)
    category = _classify_heuristic(query, entities)
    confidence = "heuristic"

    if category is None:
        if llm_fallback is not None:
            category = llm_fallback(query)
            confidence = "llm_fallback"
        else:
            category = "lookup"  # safe default: retrieve broadly rather than fail closed
            confidence = "heuristic_default"

    return QueryAnalysis(query=query, category=category, confidence=confidence, **entities)


def decompose_query(analysis: QueryAnalysis) -> list[str]:
    """Break a synthesis/comparison query into retrieval-friendly sub-queries.
    Deliberately simple (template-based on detected entities), not an LLM call --
    for THIS corpus's synthesis questions, the sub-queries are mechanically
    derivable from which entities were detected (e.g. "supplier X contract terms"
    + "supplier X audit findings"), so an LLM call here would be paying for
    something a template already does correctly and more cheaply."""
    q = analysis.query
    subs = []

    if analysis.category == "comparison" and len(analysis.retailers) == 2:
        for r in analysis.retailers:
            subs.append(f"{r}: {q}")
    elif analysis.category == "comparison" and analysis.suppliers:
        for s in set(analysis.suppliers) | {s for s in SUPPLIERS if s.lower() in q.lower()}:
            subs.append(f"{s} pricing tiers")
    elif analysis.category == "synthesis":
        if analysis.suppliers:
            supplier = analysis.suppliers[0]
            subs.append(f"{supplier} corrective action clause")
            subs.append(f"{supplier} audit findings temperature excursion")
        if analysis.retailers:
            retailer = analysis.retailers[0]
            subs.append(f"{retailer} returns policy")
            subs.append("standard company spoilage return policy")
        if not subs:
            subs.append(q)
    else:
        subs.append(q)

    return subs or [q]


if __name__ == "__main__":
    test_queries = [
        "What is the maximum storage temperature for Whole Milk 1L?",
        "Compare FreshMart and MetroMart returns policies.",
        "Does the Valley Milk Producers contract trigger corrective action based on Q2 audit findings?",
        "Does FreshMart's returns policy conflict with standard company policy?",
        "Which SKU had the longest temperature excursion recorded in Q2 2026?",
        "What is the wholesale price of Greek Yogurt 500g?",
    ]
    for q in test_queries:
        analysis = classify_query(q)
        print(f"[{analysis.category:10s} | {analysis.confidence:16s}] {q}")
        print(f"    entities: skus={analysis.skus} retailers={analysis.retailers} "
              f"suppliers={analysis.suppliers} doc_ids={analysis.doc_ids}")
        if analysis.category in ("comparison", "synthesis"):
            print(f"    sub-queries: {decompose_query(analysis)}")
        print()
