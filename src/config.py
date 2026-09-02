"""
Central configuration helpers for the NeuZenAI RAG pipeline.

This module loads config.yaml and constructs the configured
embedder, reranker, and LLM provider.

The configuration is intentionally provider-agnostic:

    config.yaml
        |
        +--> embedder
        |
        +--> reranker
        |
        +--> llm
        |
        +--> retrieval
        |
        +--> router
        |
        +--> guardrails

Default application configuration:
    TF-IDF
    ExactMatchBoostReranker (disabled by default)
    Ollama local LLM

Optional production targets:
    BAAI/bge-small-en-v1.5
    BAAI/bge-reranker-base
    OpenAI / Anthropic
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

from src.generation import (
    AnthropicLLMClient,
    LLMClient,
    OllamaLLMClient,
    OpenAILLMClient,
    TemplateLLMClient,
)

from src.retrieval import (
    BgeCrossEncoderReranker,
    BgeEmbedder,
    ExactMatchBoostReranker,
    IdentityReranker,
    Reranker,
    TfidfEmbedder,
)


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = (
    Path(__file__).resolve().parent.parent
)

DEFAULT_CONFIG_PATH = (
    PROJECT_ROOT
    / "config.yaml"
)


# ---------------------------------------------------------------------------
# Configuration loading
# ---------------------------------------------------------------------------

def load_config(
    path: str | Path = DEFAULT_CONFIG_PATH,
) -> dict[str, Any]:
    """
    Load YAML configuration from disk.

    Parameters
    ----------
    path:
        Path to config.yaml.

    Returns
    -------
    dict
        Parsed configuration.

    Raises
    ------
    FileNotFoundError
        If config.yaml does not exist.
    """

    config_path = Path(path)

    if not config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: "
            f"{config_path}"
        )

    with config_path.open(
        "r",
        encoding="utf-8",
    ) as file:

        config = yaml.safe_load(
            file
        )

    if config is None:
        return {}

    if not isinstance(
        config,
        dict,
    ):
        raise ValueError(
            "config.yaml must contain "
            "a YAML mapping/object at the top level."
        )

    return config


# ---------------------------------------------------------------------------
# Embedder factory
# ---------------------------------------------------------------------------

def build_embedder(
    config: dict[str, Any],
):
    """
    Construct the configured embedding model.

    Supported providers:

        tfidf
            Offline sandbox implementation.

        bge
            Production BAAI/bge-small-en-v1.5
            implementation from retrieval.py.
    """

    section = config.get(
        "embedder",
        {},
    )

    provider = str(
        section.get(
            "provider",
            "tfidf",
        )
    ).lower()

    model = section.get(
        "model",
        "BAAI/bge-small-en-v1.5",
    )

    # ---------------------------------------------------------------
    # Offline sandbox
    # ---------------------------------------------------------------

    if provider == "tfidf":

        return TfidfEmbedder()

    # ---------------------------------------------------------------
    # Production BGE
    # ---------------------------------------------------------------

    if provider == "bge":

        return BgeEmbedder(
            model_name=model
        )

    raise ValueError(
        "Unsupported embedder provider: "
        f"{provider!r}. "
        "Expected one of: "
        "'tfidf', 'bge'."
    )


# ---------------------------------------------------------------------------
# Reranker factory
# ---------------------------------------------------------------------------

def build_reranker(
    config: dict[str, Any],
) -> Reranker:
    """
    Construct the configured reranker.

    If reranker.enabled is false, an IdentityReranker is returned.

    Supported providers:

        exact_match_boost
            Offline sandbox stand-in.

        bge_cross_encoder
            Production BAAI/bge-reranker-base.
    """

    section = config.get(
        "reranker",
        {},
    )

    enabled = bool(
        section.get(
            "enabled",
            False,
        )
    )

    # ---------------------------------------------------------------
    # Reranker disabled
    # ---------------------------------------------------------------

    if not enabled:

        return IdentityReranker()

    provider = str(
        section.get(
            "provider",
            "exact_match_boost",
        )
    ).lower()

    model = section.get(
        "model",
        "BAAI/bge-reranker-base",
    )

    # ---------------------------------------------------------------
    # Sandbox reranker
    # ---------------------------------------------------------------

    if provider == "exact_match_boost":

        return ExactMatchBoostReranker()

    # ---------------------------------------------------------------
    # Production BGE cross encoder
    # ---------------------------------------------------------------

    if provider == "bge_cross_encoder":

        return BgeCrossEncoderReranker(
            model_name=model
        )

    raise ValueError(
        "Unsupported reranker provider: "
        f"{provider!r}. "
        "Expected one of: "
        "'exact_match_boost', "
        "'bge_cross_encoder'."
    )


# ---------------------------------------------------------------------------
# LLM factory
# ---------------------------------------------------------------------------

def build_llm_client(
    config: dict[str, Any],
) -> LLMClient:
    """
    Construct the configured LLM client.

    Supported providers:

        ollama
            Local Ollama model.

        template
            Deterministic offline test client.

        openai
            Production OpenAI client.

        anthropic
            Production Anthropic client.
    """

    section = config.get(
        "llm",
        {},
    )

    provider = str(
        section.get(
            "provider",
            "ollama",
        )
    ).lower()

    model = section.get(
        "model"
    )

    # ---------------------------------------------------------------
    # Offline sandbox
    # ---------------------------------------------------------------

    if provider == "template":

        return TemplateLLMClient()

    # ---------------------------------------------------------------
    # Ollama
    # ---------------------------------------------------------------

    if provider == "ollama":

        if model:
            return OllamaLLMClient(
                model=model
            )

        return OllamaLLMClient()

    # ---------------------------------------------------------------
    # OpenAI
    # ---------------------------------------------------------------

    if provider == "openai":

        if model:
            return OpenAILLMClient(
                model=model
            )

        return OpenAILLMClient()

    # ---------------------------------------------------------------
    # Anthropic
    # ---------------------------------------------------------------

    if provider == "anthropic":

        if model:
            return AnthropicLLMClient(
                model=model
            )

        return AnthropicLLMClient()

    raise ValueError(
        "Unsupported LLM provider: "
        f"{provider!r}. "
        "Expected one of: "
        "'ollama', 'template', 'openai', 'anthropic'."
    )


# ---------------------------------------------------------------------------
# Convenience helpers
# ---------------------------------------------------------------------------

def get_retrieval_config(
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Return retrieval configuration with safe defaults.
    """

    retrieval = config.get(
        "retrieval",
        {},
    )

    return {
        "use_bm25": retrieval.get(
            "use_bm25",
            True,
        ),
        "top_k": retrieval.get(
            "top_k",
            5,
        ),
        "candidate_pool_size": retrieval.get(
            "candidate_pool_size",
            10,
        ),
    }


def get_router_config(
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Return router configuration with safe defaults.
    """

    router = config.get(
        "router",
        {},
    )

    return {
        "llm_fallback_enabled": router.get(
            "llm_fallback_enabled",
            False,
        ),
    }


def get_guardrails_config(
    config: dict[str, Any],
) -> dict[str, Any]:
    """
    Return guardrail configuration with safe defaults.
    """

    guardrails = config.get(
        "guardrails",
        {},
    )

    return {
        "injection_scan_enabled": guardrails.get(
            "injection_scan_enabled",
            True,
        ),
        "numeric_claim_verification_enabled": guardrails.get(
            "numeric_claim_verification_enabled",
            True,
        ),
        "schema_aware_catalog_check_enabled": guardrails.get(
            "schema_aware_catalog_check_enabled",
            True,
        ),
    }


# ---------------------------------------------------------------------------
# Configuration validation
# ---------------------------------------------------------------------------

def validate_config(
    config: dict[str, Any],
) -> list[str]:
    """
    Validate configuration without constructing external providers.

    Returns a list of validation errors.

    An empty list means the configuration is structurally valid.
    """

    errors: list[str] = []

    # ---------------------------------------------------------------
    # Embedder
    # ---------------------------------------------------------------

    embedder = config.get(
        "embedder",
        {},
    )

    embedder_provider = str(
        embedder.get(
            "provider",
            "tfidf",
        )
    ).lower()

    if embedder_provider not in {
        "tfidf",
        "bge",
    }:

        errors.append(
            "embedder.provider must be "
            "'tfidf' or 'bge'."
        )

    # ---------------------------------------------------------------
    # Retrieval
    # ---------------------------------------------------------------

    retrieval = config.get(
        "retrieval",
        {},
    )

    top_k = retrieval.get(
        "top_k",
        5,
    )

    if not isinstance(
        top_k,
        int,
    ) or top_k <= 0:

        errors.append(
            "retrieval.top_k must be "
            "a positive integer."
        )

    candidate_pool_size = retrieval.get(
        "candidate_pool_size",
        10,
    )

    if (
        not isinstance(
            candidate_pool_size,
            int,
        )
        or candidate_pool_size <= 0
    ):

        errors.append(
            "retrieval.candidate_pool_size "
            "must be a positive integer."
        )

    if (
        isinstance(top_k, int)
        and isinstance(
            candidate_pool_size,
            int,
        )
        and candidate_pool_size < top_k
    ):

        errors.append(
            "retrieval.candidate_pool_size "
            "should be >= retrieval.top_k."
        )

    # ---------------------------------------------------------------
    # Reranker
    # ---------------------------------------------------------------

    reranker = config.get(
        "reranker",
        {},
    )

    reranker_provider = str(
        reranker.get(
            "provider",
            "exact_match_boost",
        )
    ).lower()

    if reranker_provider not in {
        "exact_match_boost",
        "bge_cross_encoder",
    }:

        errors.append(
            "reranker.provider must be "
            "'exact_match_boost' or "
            "'bge_cross_encoder'."
        )

    # ---------------------------------------------------------------
    # LLM
    # ---------------------------------------------------------------

    llm = config.get(
        "llm",
        {},
    )

    llm_provider = str(
        llm.get(
            "provider",
            "ollama",
        )
    ).lower()

    if llm_provider not in {
        "ollama",
        "template",
        "openai",
        "anthropic",
    }:

        errors.append(
            "llm.provider must be "
            "'ollama', 'template', 'openai', "
            "or 'anthropic'."
        )

    return errors


# ---------------------------------------------------------------------------
# Standalone configuration test
# ---------------------------------------------------------------------------

if __name__ == "__main__":

    config = load_config()

    print(
        "Loaded configuration from:"
    )

    print(
        DEFAULT_CONFIG_PATH
    )

    errors = validate_config(
        config
    )

    if errors:

        print(
            "\nConfiguration errors:"
        )

        for error in errors:
            print(
                f"  - {error}"
            )

        raise SystemExit(1)

    print(
        "\nConfiguration is valid."
    )

    # Show which providers would be selected.
    # We intentionally do not instantiate BGE/OpenAI/Anthropic here unless
    # they are configured, because doing so may require downloaded models
    # or API credentials.

    print(
        "\nConfigured providers:"
    )

    print(
        "  Embedder:",
        config.get(
            "embedder",
            {},
        ).get(
            "provider",
            "tfidf",
        ),
    )

    print(
        "  Reranker:",
        (
            "disabled"
            if not config.get(
                "reranker",
                {},
            ).get(
                "enabled",
                False,
            )
            else config.get(
                "reranker",
                {},
            ).get(
                "provider",
                "exact_match_boost",
            )
        ),
    )

    print(
        "  LLM:",
        config.get(
            "llm",
            {},
        ).get(
            "provider",
            "template",
        ),
    )

    retrieval_config = (
        get_retrieval_config(
            config
        )
    )

    print(
        "\nRetrieval configuration:"
    )

    print(
        "  BM25:",
        retrieval_config[
            "use_bm25"
        ],
    )

    print(
        "  top_k:",
        retrieval_config[
            "top_k"
        ],
    )

    print(
        "  candidate_pool_size:",
        retrieval_config[
            "candidate_pool_size"
        ],
    )