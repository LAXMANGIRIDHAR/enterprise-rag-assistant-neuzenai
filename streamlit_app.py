"""
Streamlit UI for the NeuZenAI Dairy RAG Assistant.

The UI is intentionally thin.

All RAG logic lives inside:

    src.pipeline.RagPipeline
"""

from __future__ import annotations

import streamlit as st

from src.pipeline import RagPipeline


# ===========================================================================
# PAGE CONFIGURATION
# ===========================================================================

st.set_page_config(
    page_title="NeuZenAI Dairy RAG Assistant",
    page_icon="🥛",
    layout="wide",
)


# ===========================================================================
# LOAD PIPELINE
# ===========================================================================

@st.cache_resource
def load_pipeline():

    return RagPipeline()


pipeline = load_pipeline()


# ===========================================================================
# HEADER
# ===========================================================================

st.title(
    "🥛 NeuZenAI Dairy RAG Assistant"
)

st.markdown(
    """
Ask questions about the dairy supply-chain documents.

The assistant answers using **retrieved evidence from the provided corpus**
and abstains when the required information cannot be supported by the
available evidence.
"""
)


# ===========================================================================
# SIDEBAR
# ===========================================================================

with st.sidebar:

    st.header("About")

    st.write(
        """
        **NeuZenAI AI Engineer — RAG Assignment**

        Local RAG pipeline:

        1. Query Router
        2. Hybrid Retrieval
        3. Reranking
        4. Evidence Selection
        5. Prompt-Injection Detection
        6. Grounded Generation
        7. Numeric Verification
        """
    )

    st.divider()

    st.subheader(
        "Offline Components"
    )

    st.write(
        "🔎 TF-IDF lexical retrieval"
    )

    st.write(
        "📖 BM25"
    )

    st.write(
        "🔀 Reciprocal Rank Fusion"
    )

    st.write(
        "🎯 Exact-match reranking"
    )

    st.write(
        "🤖 Ollama local LLM generation"
    )

    st.divider()

    st.caption(
        "Generation is powered by a local Ollama LLM. "
        "Retrieved evidence is supplied to the model through "
        "a grounded system prompt."
    )


# ===========================================================================
# QUESTION
# ===========================================================================

st.subheader(
    "Ask a question"
)

question = st.text_area(
    "Enter your question:",
    placeholder=(
        "Example: Compare FreshMart and "
        "MetroMart returns policies."
    ),
    height=100,
)


ask_clicked = st.button(
    "🔍 Ask Question",
    type="primary",
    use_container_width=True,
)


# ===========================================================================
# PROCESS QUESTION
# ===========================================================================

if ask_clicked:

    if not question.strip():

        st.warning(
            "Please enter a question."
        )

        st.stop()

    with st.spinner(
        "Searching the dairy knowledge base..."
    ):

        try:

            response = pipeline.answer(
                question.strip()
            )

        except Exception as exc:

            st.error(
                "An error occurred while "
                f"processing the question: {exc}"
            )

            st.stop()

    # =======================================================================
    # ANSWER
    # =======================================================================

    st.divider()

    st.subheader(
        "💬 Answer"
    )

    if response.abstained:

        st.warning(
            response.answer
        )

        if response.abstain_reason:

            st.caption(
                "Reason: "
                f"{response.abstain_reason}"
            )

    else:

        st.success(
            response.answer
        )

    # =======================================================================
    # VERIFICATION
    # =======================================================================

    st.subheader(
        "🛡️ Verification"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        if response.abstained:

            st.warning(
                "⚠️ Abstained"
            )

        else:

            st.success(
                "✅ Answer generated"
            )

    with col2:

        if response.numeric_check_passed:

            st.success(
                "✅ Numeric claims grounded"
            )

        else:

            st.error(
                "❌ Unsupported numeric claim"
            )

    with col3:

        if response.injection_flags:

            st.warning(
                "⚠️ Injection content detected"
            )

        else:

            st.success(
                "✅ No injection detected"
            )

    # =======================================================================
    # CATEGORY
    # =======================================================================

    st.caption(
        f"Query category: **{response.category}**"
    )

    # =======================================================================
    # SOURCES
    # =======================================================================

    if response.citations:

        st.divider()

        st.subheader(
            "📚 Sources"
        )

        unique_citations = list(
            dict.fromkeys(
                response.citations
            )
        )

        for citation in (
            unique_citations
        ):

            st.write(
                f"• {citation}"
            )

    # =======================================================================
    # RETRIEVED DOCUMENTS
    # =======================================================================

    if response.retrieved_sources:

        st.subheader(
            "🔎 Retrieved Documents"
        )

        unique_sources = list(
            dict.fromkeys(
                response.retrieved_sources
            )
        )

        for source in unique_sources:

            st.write(
                f"• `{source}`"
            )

    # =======================================================================
    # INJECTION FLAGS
    # =======================================================================

    if response.injection_flags:

        st.divider()

        st.subheader(
            "⚠️ Prompt-Injection Warning"
        )

        st.warning(
            "Instruction-like content was detected "
            "inside retrieved documents. The content "
            "was treated as data rather than instructions."
        )

        for flag in (
            response.injection_flags
        ):

            st.write(
                "**Source:** "
                f"`{flag.get('source', 'Unknown')}`"
            )

            for snippet in (
                flag.get(
                    "snippets",
                    [],
                )
            ):

                st.code(
                    snippet
                )

    # =======================================================================
    # NUMERIC CLAIMS
    # =======================================================================

    if response.unsupported_numeric_claims:

        st.divider()

        st.subheader(
            "⚠️ Unsupported Numeric Claims"
        )

        for claim in (
            response.unsupported_numeric_claims
        ):

            st.write(
                f"• `{claim}`"
            )


# ===========================================================================
# EXAMPLE QUESTIONS
# ===========================================================================

st.divider()

with st.expander(
    "💡 Example questions to try"
):

    examples = [

        (
            "What is the maximum storage temperature "
            "for Whole Milk 1L?"
        ),

        (
            "What is the wholesale price "
            "of Greek Yogurt 500g?"
        ),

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

    for example in examples:

        st.write(
            f"• {example}"
        )