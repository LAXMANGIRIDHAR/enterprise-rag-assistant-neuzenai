"""
Retrieval layer.

Provides:

    - TF-IDF lexical retrieval for offline sandbox
    - BGE dense retrieval for production
    - BM25 lexical retrieval
    - Reciprocal Rank Fusion
    - Metadata filtering
    - Exact-match reranking for offline sandbox
    - BGE cross-encoder reranking for production

IMPORTANT
---------
TF-IDF is only a sandbox substitute.

It must NOT be reported as BGE embedding performance.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ===========================================================================
# EMBEDDER INTERFACE
# ===========================================================================

class Embedder(Protocol):

    def fit(
        self,
        texts: list[str],
    ) -> None:
        ...

    def embed(
        self,
        texts: list[str],
    ) -> np.ndarray:
        ...

    def corpus_matrix(
        self,
    ) -> np.ndarray:
        ...


# ===========================================================================
# TF-IDF EMBEDDER
# ===========================================================================

class TfidfEmbedder:

    def __init__(self):

        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2),
            sublinear_tf=True,
            min_df=1,
        )

        self._fitted_matrix = None

    def fit(
        self,
        texts: list[str],
    ) -> None:

        self._fitted_matrix = (
            self.vectorizer.fit_transform(
                texts
            )
        )

    def embed(
        self,
        texts: list[str],
    ) -> np.ndarray:

        return (
            self.vectorizer
            .transform(texts)
            .toarray()
        )

    def corpus_matrix(
        self,
    ) -> np.ndarray:

        if self._fitted_matrix is None:

            raise RuntimeError(
                "TfidfEmbedder.fit() must be "
                "called before corpus_matrix()."
            )

        return self._fitted_matrix.toarray()


# ===========================================================================
# BGE EMBEDDER
# ===========================================================================

class BgeEmbedder:

    def __init__(
        self,
        model_name: str = (
            "BAAI/bge-small-en-v1.5"
        ),
    ):

        try:

            from sentence_transformers import (
                SentenceTransformer,
            )

        except ImportError as exc:

            raise ImportError(
                "BgeEmbedder requires "
                "sentence-transformers."
            ) from exc

        self.model_name = model_name

        self.model = SentenceTransformer(
            model_name
        )

        self._fitted_matrix = None

    def fit(
        self,
        texts: list[str],
    ) -> None:

        self._fitted_matrix = self.embed(
            texts
        )

    def embed(
        self,
        texts: list[str],
    ) -> np.ndarray:

        embeddings = self.model.encode(
            texts,
            normalize_embeddings=True,
            convert_to_numpy=True,
        )

        return np.asarray(
            embeddings
        )

    def corpus_matrix(
        self,
    ) -> np.ndarray:

        if self._fitted_matrix is None:

            raise RuntimeError(
                "BgeEmbedder.fit() must be "
                "called before corpus_matrix()."
            )

        return self._fitted_matrix


# ===========================================================================
# SCORED CHUNK
# ===========================================================================

@dataclass
class ScoredChunk:

    chunk_idx: int
    score: float


# ===========================================================================
# DENSE INDEX
# ===========================================================================

class DenseIndex:

    def __init__(
        self,
        embedder: Embedder,
    ):

        self.embedder = embedder

        self.chunk_texts: list[str] = []

        self.matrix: np.ndarray | None = None

    def build(
        self,
        chunk_texts: list[str],
    ) -> None:

        self.chunk_texts = chunk_texts

        self.embedder.fit(
            chunk_texts
        )

        self.matrix = (
            self.embedder
            .corpus_matrix()
        )

    def search(
        self,
        query: str,
        k: int = 8,
    ) -> list[ScoredChunk]:

        if self.matrix is None:

            raise RuntimeError(
                "DenseIndex.build() must "
                "be called before search()."
            )

        if not self.chunk_texts:
            return []

        query_vector = (
            self.embedder.embed(
                [query]
            )
        )

        similarities = cosine_similarity(
            query_vector,
            self.matrix,
        )[0]

        k = min(
            k,
            len(similarities),
        )

        top_indices = np.argsort(
            -similarities
        )[:k]

        return [
            ScoredChunk(
                int(index),
                float(
                    similarities[index]
                ),
            )
            for index in top_indices
            if similarities[index] > 0
        ]


# ===========================================================================
# BM25
# ===========================================================================

_TOKEN_RE = re.compile(
    r"[A-Za-z0-9][A-Za-z0-9\-_.%]*"
)


def _tokenize(
    text: str,
) -> list[str]:

    tokens = _TOKEN_RE.findall(
        text
    )

    output = []

    for token in tokens:

        token_lower = token.lower()

        # Preserve IDs such as:
        #
        # DF-1001
        # VM-2090
        # SOP-QA-014

        if (
            re.match(
                r"^[A-Za-z]{2,}-",
                token,
            )
            or re.match(
                r"^[A-Za-z]{2,}\d",
                token,
            )
        ):

            output.append(
                token_lower
            )

            output.append(
                token
            )

        else:

            output.append(
                token_lower
            )

    return output


class BM25Index:

    def __init__(
        self,
        k1: float = 1.5,
        b: float = 0.75,
    ):

        self.k1 = k1
        self.b = b

        self.doc_tokens: list[
            list[str]
        ] = []

        self.doc_freqs = Counter()

        self.avg_doc_len = 0.0

        self.n_docs = 0

    def build(
        self,
        chunk_texts: list[str],
    ) -> None:

        self.doc_tokens = [
            _tokenize(text)
            for text in chunk_texts
        ]

        self.n_docs = len(
            self.doc_tokens
        )

        self.avg_doc_len = (
            sum(
                len(tokens)
                for tokens
                in self.doc_tokens
            )
            / max(
                self.n_docs,
                1,
            )
        )

        self.doc_freqs = Counter()

        for tokens in self.doc_tokens:

            for term in set(tokens):

                self.doc_freqs[
                    term
                ] += 1

    def _idf(
        self,
        term: str,
    ) -> float:

        df = self.doc_freqs.get(
            term,
            0,
        )

        return max(
            math.log(
                (
                    self.n_docs
                    - df
                    + 0.5
                )
                / (
                    df
                    + 0.5
                )
                + 1.0
            ),
            0.0,
        )

    def search(
        self,
        query: str,
        k: int = 8,
    ) -> list[ScoredChunk]:

        if self.n_docs == 0:
            return []

        query_terms = _tokenize(
            query
        )

        scores = np.zeros(
            self.n_docs
        )

        for doc_idx, tokens in enumerate(
            self.doc_tokens
        ):

            document_length = len(
                tokens
            )

            frequencies = Counter(
                tokens
            )

            score = 0.0

            for term in query_terms:

                frequency = frequencies.get(
                    term,
                    0,
                )

                if frequency == 0:
                    continue

                idf = self._idf(
                    term
                )

                denominator = (
                    frequency
                    + self.k1
                    * (
                        1
                        - self.b
                        + self.b
                        * document_length
                        / max(
                            self.avg_doc_len,
                            1e-9,
                        )
                    )
                )

                score += (
                    idf
                    * (
                        frequency
                        * (
                            self.k1
                            + 1
                        )
                    )
                    / max(
                        denominator,
                        1e-9,
                    )
                )

            scores[doc_idx] = score

        k = min(
            k,
            self.n_docs,
        )

        top_indices = np.argsort(
            -scores
        )[:k]

        return [
            ScoredChunk(
                int(index),
                float(
                    scores[index]
                ),
            )
            for index in top_indices
            if scores[index] > 0
        ]


# ===========================================================================
# RECIPROCAL RANK FUSION
# ===========================================================================

def reciprocal_rank_fusion(
    ranked_lists: list[
        list[ScoredChunk]
    ],
    k_constant: int = 60,
) -> list[ScoredChunk]:

    fused_scores = defaultdict(
        float
    )

    for ranked_list in ranked_lists:

        for rank, result in enumerate(
            ranked_list,
            start=1,
        ):

            fused_scores[
                result.chunk_idx
            ] += (
                1.0
                / (
                    k_constant
                    + rank
                )
            )

    fused = sorted(
        fused_scores.items(),
        key=lambda item: -item[1],
    )

    return [
        ScoredChunk(
            chunk_idx,
            score,
        )
        for chunk_idx, score
        in fused
    ]


# ===========================================================================
# METADATA FILTERING
# ===========================================================================

def _metadata_matches(
    metadata: dict[str, Any],
    metadata_filter: dict[str, Any] | None,
) -> bool:

    if not metadata_filter:
        return True

    for key, expected in (
        metadata_filter.items()
    ):

        actual = metadata.get(
            key
        )

        if isinstance(
            expected,
            (
                list,
                tuple,
                set,
                frozenset,
            ),
        ):

            if actual not in expected:
                return False

        else:

            if actual != expected:
                return False

    return True


def filter_scored_chunks_by_metadata(
    results: list[ScoredChunk],
    chunk_metadata: list[
        dict[str, Any]
    ],
    metadata_filter: dict[
        str,
        Any,
    ]
    | None,
) -> list[ScoredChunk]:

    if not metadata_filter:
        return results

    filtered = []

    for result in results:

        if result.chunk_idx < 0:
            continue

        if (
            result.chunk_idx
            >= len(chunk_metadata)
        ):
            continue

        if _metadata_matches(
            chunk_metadata[
                result.chunk_idx
            ],
            metadata_filter,
        ):

            filtered.append(
                result
            )

    return filtered


# ===========================================================================
# HYBRID RETRIEVER
# ===========================================================================

class HybridRetriever:

    def __init__(
        self,
        dense_index: DenseIndex,
        bm25_index: BM25Index,
        chunk_metadata: list[
            dict[str, Any]
        ]
        | None = None,
    ):

        self.dense_index = dense_index
        self.bm25_index = bm25_index

        self.chunk_metadata = (
            chunk_metadata
            if chunk_metadata is not None
            else [
                {}
                for _ in dense_index.chunk_texts
            ]
        )

        if len(
            self.chunk_metadata
        ) != len(
            dense_index.chunk_texts
        ):

            raise ValueError(
                "chunk_metadata length must "
                "match indexed documents."
            )

    def search(
        self,
        query: str,
        k: int = 8,
        use_bm25: bool = True,
        metadata_filter: dict[
            str,
            Any,
        ]
        | None = None,
    ) -> list[ScoredChunk]:

        # --------------------------------------------------------------
        # Candidate pool
        # --------------------------------------------------------------

        if metadata_filter:

            dense_k = len(
                self.dense_index.chunk_texts
            )

            bm25_k = (
                self.bm25_index.n_docs
            )

        else:

            dense_k = max(
                k * 3,
                15,
            )

            bm25_k = max(
                k * 3,
                15,
            )

        # --------------------------------------------------------------
        # Dense retrieval
        # --------------------------------------------------------------

        dense_results = (
            self.dense_index.search(
                query,
                k=dense_k,
            )
        )

        dense_results = (
            filter_scored_chunks_by_metadata(
                dense_results,
                self.chunk_metadata,
                metadata_filter,
            )
        )

        # --------------------------------------------------------------
        # Dense-only
        # --------------------------------------------------------------

        if not use_bm25:

            return dense_results[:k]

        # --------------------------------------------------------------
        # BM25
        # --------------------------------------------------------------

        bm25_results = (
            self.bm25_index.search(
                query,
                k=bm25_k,
            )
        )

        bm25_results = (
            filter_scored_chunks_by_metadata(
                bm25_results,
                self.chunk_metadata,
                metadata_filter,
            )
        )

        # --------------------------------------------------------------
        # Hybrid fusion
        # --------------------------------------------------------------

        fused = reciprocal_rank_fusion(
            [
                dense_results,
                bm25_results,
            ]
        )

        return fused[:k]


# ===========================================================================
# RERANKER INTERFACE
# ===========================================================================

class Reranker(Protocol):

    def rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
        chunk_texts: list[str],
    ) -> list[ScoredChunk]:
        ...


# ===========================================================================
# IDENTITY RERANKER
# ===========================================================================

class IdentityReranker:

    def rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
        chunk_texts: list[str],
    ) -> list[ScoredChunk]:

        return candidates


# ===========================================================================
# EXACT MATCH RERANKER
# ===========================================================================

_EXACT_PATTERN = re.compile(
    r"[A-Z]{2,}-\d+"
    r"|"
    r"\b\d+(?:,\d{3})*\.\d+\b"
    r"|"
    r"\b\d+(?:,\d{3})*%?\b"
)


class ExactMatchBoostReranker:

    def __init__(
        self,
        boost_weight: float = 0.15,
    ):

        self.boost_weight = (
            boost_weight
        )

    def rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
        chunk_texts: list[str],
    ) -> list[ScoredChunk]:

        if not candidates:
            return []

        query_identifiers = set(
            _EXACT_PATTERN.findall(
                query
            )
        )

        # --------------------------------------------------------------
        # Also extract important quoted phrases
        # --------------------------------------------------------------

        quoted_terms = re.findall(
            r'"([^"]+)"',
            query,
        )

        query_identifiers.update(
            quoted_terms
        )

        if not query_identifiers:
            return candidates

        n_docs = len(
            chunk_texts
        )

        document_frequency = {}

        for identifier in (
            query_identifiers
        ):

            document_frequency[
                identifier
            ] = sum(
                1
                for text in chunk_texts
                if identifier.lower()
                in text.lower()
            )

        rescored = []

        for candidate in candidates:

            text = chunk_texts[
                candidate.chunk_idx
            ]

            boost = 0.0

            for identifier in (
                query_identifiers
            ):

                if (
                    identifier.lower()
                    not in text.lower()
                ):
                    continue

                df = document_frequency[
                    identifier
                ]

                idf = math.log(
                    (n_docs + 1)
                    / (df + 1)
                )

                boost += (
                    self.boost_weight
                    * idf
                )

            rescored.append(
                ScoredChunk(
                    candidate.chunk_idx,
                    candidate.score + boost,
                )
            )

        rescored.sort(
            key=lambda item: -item.score
        )

        return rescored


# ===========================================================================
# BGE CROSS ENCODER
# ===========================================================================

class BgeCrossEncoderReranker:

    def __init__(
        self,
        model_name: str = (
            "BAAI/bge-reranker-base"
        ),
    ):

        try:

            from sentence_transformers import (
                CrossEncoder,
            )

        except ImportError as exc:

            raise ImportError(
                "BgeCrossEncoderReranker requires "
                "sentence-transformers."
            ) from exc

        self.model_name = model_name

        self.model = CrossEncoder(
            model_name
        )

    def rerank(
        self,
        query: str,
        candidates: list[ScoredChunk],
        chunk_texts: list[str],
    ) -> list[ScoredChunk]:

        if not candidates:
            return []

        pairs = [
            (
                query,
                chunk_texts[
                    candidate.chunk_idx
                ],
            )
            for candidate in candidates
        ]

        scores = self.model.predict(
            pairs
        )

        rescored = [
            ScoredChunk(
                candidate.chunk_idx,
                float(score),
            )
            for candidate, score
            in zip(
                candidates,
                scores,
            )
        ]

        rescored.sort(
            key=lambda item: -item.score
        )

        return rescored


# ===========================================================================
# SMOKE TEST
# ===========================================================================

if __name__ == "__main__":

    texts = [

        (
            "Whole Milk 1L DF-1001 has a "
            "maximum storage temperature of 4 C."
        ),

        (
            "FreshMart allows spoiled dairy "
            "returns within 24 hours of delivery."
        ),

        (
            "MetroMart allows spoiled dairy "
            "returns within 48 hours of delivery."
        ),

        (
            "Valley Milk Producers Tier 3 discount "
            "is 7 percent at over 25000 units."
        ),
    ]

    metadata = [

        {
            "source": "product_catalog.csv",
            "document_type": "product_catalog",
            "sku": "DF-1001",
        },

        {
            "source": "retailer_agreement_freshmart.docx",
            "document_type": "retailer_agreement",
            "retailer": "FreshMart",
        },

        {
            "source": "retailer_agreement_metromart.docx",
            "document_type": "retailer_agreement",
            "retailer": "MetroMart",
        },

        {
            "source": "supplier_contract_valleymilk.docx",
            "document_type": "supplier_contract",
            "supplier": "Valley Milk Producers",
        },
    ]

    dense = DenseIndex(
        TfidfEmbedder()
    )

    dense.build(
        texts
    )

    bm25 = BM25Index()

    bm25.build(
        texts
    )

    hybrid = HybridRetriever(
        dense,
        bm25,
        metadata,
    )

    queries = [
        "DF-1001 maximum storage temperature",
        "FreshMart returns",
        "MetroMart returns",
        "Valley Milk discount",
    ]

    for query in queries:

        results = hybrid.search(
            query,
            k=3,
        )

        print(
            f"\nQuery: {query}"
        )

        for result in results:

            print(
                result.chunk_idx,
                round(
                    result.score,
                    4,
                ),
                texts[
                    result.chunk_idx
                ],
            )