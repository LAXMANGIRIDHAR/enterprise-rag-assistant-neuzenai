"""
Query understanding: classification, entity extraction, and decomposition.

Design
------
Heuristic-first routing is used because this assignment corpus has strong
lexical signals for query intent.

Important routing principle:
having multiple entities does NOT automatically mean the query is a
synthesis query.

For example:

"What percentage of the promotional discount does DairyFresh Cooperative
fund under the FreshMart agreement?"

mentions both a supplier and retailer, but the answer exists in a single
FreshMart agreement section. Therefore this is a structured/tabular lookup,
not synthesis.

Synthesis is reserved for questions that genuinely require combining
multiple pieces of evidence.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field


# ============================================================================
# ENTITY DEFINITIONS
# ============================================================================

RETAILERS = [
    "FreshMart",
    "MetroMart",
]

# Canonical supplier names.
# Aliases are handled during extraction so "DairyFresh" and
# "DairyFresh Cooperative" do not become two separate suppliers.
SUPPLIER_ALIASES = {
    "DairyFresh Cooperative": [
        "dairyfresh cooperative",
        "dairyfresh",
    ],
    "Valley Milk Producers": [
        "valley milk producers",
        "valley milk",
    ],
}

SKU_RE = re.compile(
    r"\b(?:DF|VM)-\d{3,4}\b",
    re.IGNORECASE,
)

DOC_ID_RE = re.compile(
    r"\b(?:SOP-QA|CTR-SUP|CTR-RET)-[\w-]+\b",
    re.IGNORECASE,
)


# ============================================================================
# QUERY SIGNALS
# ============================================================================

COMPARISON_SIGNALS = [
    " vs ",
    " versus ",
    "compare",
    "comparison",
    "difference between",
    "differ from",
    "different from",
    "better",
    "which supplier",
    "which retailer",
    "which of",
    "between",
]

CONFLICT_SIGNALS = [
    "conflict",
    "contradict",
    "inconsistent",
    "standard policy",
    "override",
]

TABULAR_SIGNALS = [
    "how many",
    "how much",
    "percentage",
    "%",
    "hours",
    "days",
    "temperature",
    "discount",
    "penalty",
    "cap",
    "tier",
    "price",
    "cost",
    "longest",
    "shortest",
    "most",
    "least",
    "quantity",
    "minimum order",
    "maximum order",
    "minimum",
    "maximum",
    "shelf life",
    "duration",
]

# These signals indicate that the answer requires combining evidence,
# rather than simply retrieving one fact.
SYNTHESIS_SIGNALS = [
    "trigger",
    "based on",
    "based upon",
    "in light of",
    "given that",
    "associated with both",
    "associated with the two",
    "why",
    "because",
    "based on the findings",
    "corrective action",
    "joint corrective-action",
]


# ============================================================================
# QUERY ANALYSIS
# ============================================================================

@dataclass
class QueryAnalysis:

    query: str

    # lookup | comparison | conflict | tabular | synthesis
    category: str

    # heuristic | llm_fallback | heuristic_default
    confidence: str

    skus: list[str] = field(
        default_factory=list
    )

    retailers: list[str] = field(
        default_factory=list
    )

    suppliers: list[str] = field(
        default_factory=list
    )

    doc_ids: list[str] = field(
        default_factory=list
    )

    sub_queries: list[str] = field(
        default_factory=list
    )


# ============================================================================
# ENTITY EXTRACTION
# ============================================================================

def _extract_entities(
    query: str,
) -> dict:

    q_lower = query.lower()

    # ------------------------------------------------------------------
    # Retailers
    # ------------------------------------------------------------------

    matched_retailers = [
        retailer
        for retailer in RETAILERS
        if retailer.lower() in q_lower
    ]

    # ------------------------------------------------------------------
    # Suppliers
    # ------------------------------------------------------------------
    # Convert aliases to canonical names.
    #
    # Example:
    # "DairyFresh Cooperative" -> ["DairyFresh Cooperative"]
    #
    # NOT:
    # ["DairyFresh Cooperative", "DairyFresh"]
    # ------------------------------------------------------------------

    matched_suppliers = []

    for canonical, aliases in SUPPLIER_ALIASES.items():

        if any(
            alias in q_lower
            for alias in aliases
        ):
            matched_suppliers.append(
                canonical
            )

    # ------------------------------------------------------------------
    # Return
    # ------------------------------------------------------------------

    return {
        "skus": SKU_RE.findall(query),

        "retailers": matched_retailers,

        "suppliers": matched_suppliers,

        "doc_ids": DOC_ID_RE.findall(query),
    }


# ============================================================================
# HEURISTIC CLASSIFICATION
# ============================================================================

def _classify_heuristic(
    query: str,
    entities: dict,
) -> str | None:

    q_lower = query.lower()

    # ------------------------------------------------------------------
    # 1. CONFLICT
    # ------------------------------------------------------------------
    # Highest priority because conflict questions have a very specific
    # semantic meaning.
    # ------------------------------------------------------------------

    if any(
        signal in q_lower
        for signal in CONFLICT_SIGNALS
    ):
        return "conflict"

    # ------------------------------------------------------------------
    # 2. COMPARISON
    # ------------------------------------------------------------------
    #
    # Comparison must be checked before "discount", "percentage",
    # "quantity", etc.
    #
    # Example:
    #
    # "Which supplier offers a better pricing discount?"
    #
    # contains "discount", but it is a comparison.
    # ------------------------------------------------------------------

    if any(
        signal in q_lower
        for signal in COMPARISON_SIGNALS
    ):
        return "comparison"

    # ------------------------------------------------------------------
    # 3. SYNTHESIS
    # ------------------------------------------------------------------
    #
    # IMPORTANT:
    # Do NOT classify based merely on number of entity types.
    #
    # Q14:
    # supplier + retailer
    #
    # is still a single-document factual lookup.
    # ------------------------------------------------------------------

    if any(
        signal in q_lower
        for signal in SYNTHESIS_SIGNALS
    ):
        return "synthesis"

    # ------------------------------------------------------------------
    # 4. TABULAR / STRUCTURED FACT
    # ------------------------------------------------------------------

    if any(
        signal in q_lower
        for signal in TABULAR_SIGNALS
    ):
        return "tabular"

    # ------------------------------------------------------------------
    # 5. LOOKUP
    # ------------------------------------------------------------------

    if (
        entities["skus"]
        or entities["retailers"]
        or entities["suppliers"]
        or entities["doc_ids"]
    ):
        return "lookup"

    # ------------------------------------------------------------------
    # 6. UNKNOWN
    # ------------------------------------------------------------------

    return None


# ============================================================================
# PUBLIC CLASSIFIER
# ============================================================================

def classify_query(
    query: str,
    llm_fallback=None,
) -> QueryAnalysis:

    entities = _extract_entities(
        query
    )

    category = _classify_heuristic(
        query,
        entities,
    )

    confidence = "heuristic"

    # ------------------------------------------------------------------
    # Optional LLM fallback
    # ------------------------------------------------------------------

    if category is None:

        if llm_fallback is not None:

            category = llm_fallback(
                query
            )

            confidence = "llm_fallback"

        else:

            # Safe default:
            # retrieve broadly rather than fail closed.
            category = "lookup"

            confidence = "heuristic_default"

    return QueryAnalysis(
        query=query,
        category=category,
        confidence=confidence,
        **entities,
    )


# ============================================================================
# QUERY DECOMPOSITION
# ============================================================================

def decompose_query(
    analysis: QueryAnalysis,
) -> list[str]:

    """
    Break synthesis/comparison questions into retrieval-friendly
    sub-queries.

    IMPORTANT:
    Lookup/tabular questions are never decomposed.

    This prevents a question such as:

        "What percentage of the promotional discount does DairyFresh
         Cooperative fund under the FreshMart agreement?"

    from being transformed into unrelated queries such as:

        "FreshMart returns policy"
        "DairyFresh corrective action clause"
    """

    query = analysis.query

    subs: list[str] = []

    # ------------------------------------------------------------------
    # COMPARISON: two retailers
    # ------------------------------------------------------------------

    if (
        analysis.category == "comparison"
        and len(analysis.retailers) >= 2
    ):

        for retailer in analysis.retailers:

            subs.append(
                f"{retailer}: {query}"
            )

    # ------------------------------------------------------------------
    # COMPARISON: suppliers
    # ------------------------------------------------------------------

    elif (
        analysis.category == "comparison"
        and len(analysis.suppliers) >= 2
    ):

        for supplier in analysis.suppliers:

            subs.append(
                f"{supplier} pricing tiers"
            )

            subs.append(
                f"{supplier} contract terms"
            )

    # ------------------------------------------------------------------
    # SYNTHESIS: supplier + audit
    # ------------------------------------------------------------------

    elif analysis.category == "synthesis":

        if analysis.suppliers:

            supplier = (
                analysis.suppliers[0]
            )

            # Only use these templates for questions that actually
            # indicate supplier corrective-action / audit synthesis.
            subs.append(
                f"{supplier} corrective action clause"
            )

            subs.append(
                f"{supplier} audit findings temperature excursion"
            )

        # --------------------------------------------------------------
        # SYNTHESIS: retailer + standard policy
        # --------------------------------------------------------------

        if analysis.retailers:

            retailer = (
                analysis.retailers[0]
            )

            subs.append(
                f"{retailer} returns policy"
            )

            subs.append(
                "standard company spoilage return policy"
            )

        # --------------------------------------------------------------
        # Generic synthesis fallback
        # --------------------------------------------------------------

        if not subs:

            subs.append(
                query
            )

    # ------------------------------------------------------------------
    # LOOKUP / TABULAR / CONFLICT
    # ------------------------------------------------------------------

    else:

        subs.append(
            query
        )

    return subs or [query]


# ============================================================================
# TEST / DEBUG
# ============================================================================

if __name__ == "__main__":

    test_queries = [

        # --------------------------------------------------------------
        # Lookup
        # --------------------------------------------------------------

        "What is the maximum storage temperature for Whole Milk 1L?",

        # --------------------------------------------------------------
        # Comparison
        # --------------------------------------------------------------

        "Compare FreshMart and MetroMart returns policies.",

        "Which supplier offers a better pricing discount at 30,000 units/month volume — DairyFresh Cooperative or Valley Milk Producers?",

        "Compare the contract term length between the two supplier agreements.",

        # --------------------------------------------------------------
        # Synthesis
        # --------------------------------------------------------------

        "Does the Valley Milk Producers contract trigger corrective action based on Q2 audit findings?",

        "Which delivery dock window is associated with both Q2 2026 repeat-offender SKUs?",

        # --------------------------------------------------------------
        # Conflict
        # --------------------------------------------------------------

        "Does FreshMart's returns policy conflict with standard company policy?",

        # --------------------------------------------------------------
        # Tabular
        # --------------------------------------------------------------

        "Which SKU had the longest temperature excursion recorded in Q2 2026?",

        "What percentage of the promotional discount does DairyFresh Cooperative fund under the FreshMart agreement?",

        "What is the wholesale price of Greek Yogurt 500g?",

    ]

    for query in test_queries:

        analysis = classify_query(
            query
        )

        print(
            f"[{analysis.category:10s} | "
            f"{analysis.confidence:18s}] "
            f"{query}"
        )

        print(
            f"    entities: "
            f"skus={analysis.skus} "
            f"retailers={analysis.retailers} "
            f"suppliers={analysis.suppliers} "
            f"doc_ids={analysis.doc_ids}"
        )

        if analysis.category in {
            "comparison",
            "synthesis",
        }:

            print(
                f"    sub-queries: "
                f"{decompose_query(analysis)}"
            )

        print()