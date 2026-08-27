"""
Retrieval layer: lexical (BM25) search, a TF-IDF sandbox stand-in for dense
embedding search, hybrid fusion, and an optional reranking stage.

--------------------------------------------------------------------------------
TERMINOLOGY -- read this before trusting any number produced by this module
--------------------------------------------------------------------------------
This module does NOT implement dense (neural embedding) retrieval. The intended
production embedder is BAAI/bge-small-en-v1.5 via sentence-transformers; this
sandbox has no internet access to download it, so `TfidfEmbedder` below stands in
for it during development. TF-IDF is SPARSE LEXICAL retrieval (weighted word/
n-gram overlap) -- it has no semantic generalization and is architecturally
unrelated to a dense embedding model, even though both produce a vector to run
cosine similarity over. Calling it "dense retrieval" anywhere (code, logs, the
eval report) would be a real, catchable inaccuracy. Everywhere numbers from this
substitute are reported, they must be labeled "TF-IDF (lexical) baseline --
sandbox substitute for BGE", not "dense retrieval", and treated as pipeline-
validation results, not production retrieval-quality results.

The `Embedder` Protocol exists so the real swap is a one-line change
(`Embedder = BgeEmbedder()`), not a rewrite of `DenseIndex`/`HybridRetriever`.
--------------------------------------------------------------------------------

BM25 is implemented directly (~40 lines, standard Okapi BM25) rather than pulling in
the `rank_bm25` package -- it's a small, well-defined algorithm, easy to unit-test,
and removes a dependency. This was originally forced by the same offline constraint,
but it's a reasonable permanent choice regardless: one fewer third-party package for
an algorithm this size is a legitimate simplicity win, not just a workaround.

Hybrid fusion uses Reciprocal Rank Fusion (RRF), not a weighted sum of raw scores.
Reasoning: TF-IDF cosine similarity and BM25 score are on different, incomparable
scales, and that scale relationship shifts with corpus/query -- a weighted average
of the two would need constant re-tuning. RRF only uses each method's RANK order,
not its raw score, so it needs no tuning and no score normalization step, at the
cost of being a slightly cruder signal than a well-tuned weighted blend would be.

Reranking is a separate, explicitly optional stage (see Reranker Protocol below) --
per the project's own evaluation philosophy, it is measured before being trusted,
not assumed to help. The production target is a BGE cross-encoder
(BAAI/bge-reranker-base), not runnable in this sandbox either; `ExactMatchBoostReranker`
is a real, if much simpler, reranking strategy used here as a sandbox-testable
stand-in -- it is a legitimate technique in its own right (boosting chunks that
contain literal query terms like SKU codes or numbers), not a fake or manufactured
substitute, but it is NOT equivalent to a neural cross-encoder and is labeled as
such everywhere its results are reported.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Protocol

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------------------------------
# Dense embedder interface
# --------------------------------------------------------------------------
class Embedder(Protocol):
    def fit(self, texts: list[str]) -> None: ...
    def embed(self, texts: list[str]) -> np.ndarray: ...


class TfidfEmbedder:
    """Dev-mode substitute for BGE -- see module docstring. Real interface-compatible
    swap-in target: BgeEmbedder (sentence-transformers), not implemented here because
    this environment can't download model weights."""

    def __init__(self):
        self.vectorizer = TfidfVectorizer(stop_words="english", ngram_range=(1, 2))
        self._fitted_matrix = None

    def fit(self, texts: list[str]) -> None:
        self._fitted_matrix = self.vectorizer.fit_transform(texts)

    def embed(self, texts: list[str]) -> np.ndarray:
        return self.vectorizer.transform(texts).toarray()

    def corpus_matrix(self) -> np.ndarray:
        return self._fitted_matrix.toarray()


# --------------------------------------------------------------------------
# Dense index
# --------------------------------------------------------------------------
@dataclass
class ScoredChunk:
    chunk_idx: int
    score: float


class DenseIndex:
    """Interface-compatible with a real vector DB (Chroma) call shape:
    build(chunks) then search(query, k). Swapping this class body for a Chroma
    client wrapper requires no change to callers."""

    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.chunk_texts: list[str] = []
        self.matrix: np.ndarray | None = None

    def build(self, chunk_texts: list[str]) -> None:
        self.chunk_texts = chunk_texts
        self.embedder.fit(chunk_texts)
        self.matrix = self.embedder.corpus_matrix()

    def search(self, query: str, k: int = 8) -> list[ScoredChunk]:
        q_vec = self.embedder.embed([query])
        sims = cosine_similarity(q_vec, self.matrix)[0]
        top_idx = np.argsort(-sims)[:k]
        return [ScoredChunk(int(i), float(sims[i])) for i in top_idx]


# --------------------------------------------------------------------------
# Sparse index (Okapi BM25, self-implemented)
# --------------------------------------------------------------------------
_TOKEN_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]*")


def _tokenize(text: str) -> list[str]:
    # Lowercasing is intentionally skipped for tokens that look like SKU/doc IDs
    # (all-caps-plus-digits, e.g. "VM-2090", "SOP-QA-014") so exact-ID queries
    # keep an exact-case match option; everything else is lowercased normally.
    tokens = _TOKEN_RE.findall(text)
    out = []
    for t in tokens:
        if re.match(r"^[A-Z]{2,}-", t) or re.match(r"^[A-Z]{2,}\d", t):
            out.append(t)
            out.append(t.lower())
        else:
            out.append(t.lower())
    return out


class BM25Index:
    """Standard Okapi BM25 (k1=1.5, b=0.75 -- conventional defaults)."""

    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_tokens: list[list[str]] = []
        self.doc_freqs: Counter = Counter()  # term -> num docs containing it
        self.avg_doc_len: float = 0.0
        self.n_docs: int = 0

    def build(self, chunk_texts: list[str]) -> None:
        self.doc_tokens = [_tokenize(t) for t in chunk_texts]
        self.n_docs = len(self.doc_tokens)
        self.avg_doc_len = sum(len(d) for d in self.doc_tokens) / max(self.n_docs, 1)
        self.doc_freqs = Counter()
        for tokens in self.doc_tokens:
            for term in set(tokens):
                self.doc_freqs[term] += 1

    def _idf(self, term: str) -> float:
        df = self.doc_freqs.get(term, 0)
        # +0.5/+0.5 smoothing (standard BM25 IDF), floored at a small positive value
        # so a term appearing in every document doesn't produce a negative weight.
        return max(math.log((self.n_docs - df + 0.5) / (df + 0.5) + 1e-9), 1e-9)

    def search(self, query: str, k: int = 8) -> list[ScoredChunk]:
        q_terms = _tokenize(query)
        scores = np.zeros(self.n_docs)
        for i, tokens in enumerate(self.doc_tokens):
            doc_len = len(tokens)
            term_freqs = Counter(tokens)
            score = 0.0
            for term in q_terms:
                if term not in term_freqs:
                    continue
                f = term_freqs[term]
                idf = self._idf(term)
                denom = f + self.k1 * (1 - self.b + self.b * doc_len / max(self.avg_doc_len, 1e-9))
                score += idf * (f * (self.k1 + 1)) / max(denom, 1e-9)
            scores[i] = score
        top_idx = np.argsort(-scores)[:k]
        return [ScoredChunk(int(i), float(scores[i])) for i in top_idx if scores[i] > 0]


# --------------------------------------------------------------------------
# Hybrid fusion (Reciprocal Rank Fusion)
# --------------------------------------------------------------------------
def reciprocal_rank_fusion(
    ranked_lists: list[list[ScoredChunk]], k_constant: int = 60
) -> list[ScoredChunk]:
    """RRF: score(doc) = sum over each ranking of 1 / (k_constant + rank).
    k_constant=60 is the conventional default from the original RRF paper (Cormack
    et al. 2009) -- it damps the influence of a document's exact rank so #1 vs #2
    in one ranker doesn't swing the fused result as much as being present-vs-absent
    across rankers does."""
    fused_scores: dict[int, float] = defaultdict(float)
    for ranked in ranked_lists:
        for rank, sc in enumerate(ranked, start=1):
            fused_scores[sc.chunk_idx] += 1.0 / (k_constant + rank)
    fused = sorted(fused_scores.items(), key=lambda x: -x[1])
    return [ScoredChunk(idx, score) for idx, score in fused]


class HybridRetriever:
    def __init__(self, dense_index: DenseIndex, bm25_index: BM25Index):
        self.dense_index = dense_index
        self.bm25_index = bm25_index

    def search(self, query: str, k: int = 8, use_bm25: bool = True) -> list[ScoredChunk]:
        dense_results = self.dense_index.search(query, k=max(k, 15))
        if not use_bm25:
            return dense_results[:k]
        bm25_results = self.bm25_index.search(query, k=max(k, 15))
        fused = reciprocal_rank_fusion([dense_results, bm25_results])
        return fused[:k]


# --------------------------------------------------------------------------
# Reranking (optional, explicitly experimental -- see module docstring)
# --------------------------------------------------------------------------
class Reranker(Protocol):
    def rerank(self, query: str, candidates: list[ScoredChunk], chunk_texts: list[str]) -> list[ScoredChunk]: ...


class IdentityReranker:
    """No-op -- preserves whatever order the retriever produced. Used as a control
    in the reranker experiment (Configuration B), so Configuration C's delta is
    attributable to the reranker specifically, not to some other change."""

    def rerank(self, query: str, candidates: list[ScoredChunk], chunk_texts: list[str]) -> list[ScoredChunk]:
        return candidates


_QUOTED_OR_ID_RE = re.compile(r"[A-Z]{2,}-\d+|\b\d+(?:,\d{3})*\.\d+\b|\b\d{2,}(?:,\d{3})*%?\b")
# Deliberately excludes bare single-digit numbers (e.g. "3" in "3 hours") -- an
# earlier version matched any integer, which caused a real, measured regression:
# the digit "3" from a query about "3 hours" matched dozens of unrelated audit-log
# rows containing "3.5 hrs", "3.2 hrs", or dates like "2026-05-03", flooding the
# top-K with irrelevant chunks and burying the correct SOP/catalog chunks below
# rank 5 (see evaluation/retrieval_eval.py Q5 regression). Multi-digit numbers,
# decimals, percentages, and SKU/doc-ID patterns are distinctive enough to be a
# real exact-match signal; a single bare digit is not.


class ExactMatchBoostReranker:
    """Sandbox stand-in for a neural cross-encoder reranker (production target:
    BAAI/bge-reranker-base). This is a real, legitimate reranking technique on its
    own terms -- boosting candidates that contain an exact literal match for a
    SKU code, document ID, or number in the query -- not a fabricated substitute.
    It is NOT semantically equivalent to a cross-encoder: it cannot judge whether a
    chunk is a good *answer* to the query, only whether it shares literal tokens
    the query cares about. Every result from this class must be labeled as such.

    IDF-weighted, not a flat boost per match -- and this wasn't a design choice
    made in advance, it was forced by a measured failure. An earlier flat-boost
    version regressed Q5 (Hit@5 dropped) because the query's ID-like token
    "QA-014" (from "SOP-QA-014") matched EVERY audit-log chunk -- every finding in
    this corpus cites the same one SOP, so the "ID" is boilerplate, not a
    distinguishing signal, and boosting on it uniformly buried the actually
    relevant SOP/catalog chunks under a wall of irrelevant audit rows that all
    happen to share that same boilerplate reference. This is precisely the
    failure mode plain TF-IDF/BM25 already solve with IDF weighting (a term that
    appears in every document carries near-zero weight) -- so this reranker now
    reuses the same idea: a match on a term that appears in most of the corpus
    contributes almost nothing, while a match on a term that appears in only one
    or two chunks (e.g. a specific SKU) contributes a real boost.
    """

    def __init__(self, boost_weight: float = 0.15):
        self.boost_weight = boost_weight

    def rerank(self, query: str, candidates: list[ScoredChunk], chunk_texts: list[str]) -> list[ScoredChunk]:
        query_ids = set(_QUOTED_OR_ID_RE.findall(query))
        if not query_ids:
            return candidates

        n_docs = len(chunk_texts)
        doc_freq = {qid: sum(1 for t in chunk_texts if qid in t) for qid in query_ids}

        rescored = []
        for c in candidates:
            text = chunk_texts[c.chunk_idx]
            boost = 0.0
            for qid in query_ids:
                if qid not in text:
                    continue
                df = doc_freq[qid]
                idf_weight = math.log((n_docs + 1) / (df + 1))  # ~0 when df≈n_docs, large when df is small
                boost += self.boost_weight * idf_weight
            rescored.append(ScoredChunk(c.chunk_idx, c.score + boost))
        rescored.sort(key=lambda x: -x.score)
        return rescored


if __name__ == "__main__":
    # Tiny smoke test independent of the real corpus, just to confirm the pipeline wiring
    texts = [
        "The maximum storage temperature for Whole Milk 1L (DF-1001) is 4 degrees C.",
        "MetroMart shelf space commitment is 3 linear feet per dairy category.",
        "Valley Milk Producers Tier 3 discount is 7 percent at over 25000 units.",
    ]
    dense = DenseIndex(TfidfEmbedder())
    dense.build(texts)
    bm25 = BM25Index()
    bm25.build(texts)
    hybrid = HybridRetriever(dense, bm25)

    for q in ["DF-1001 max temperature", "Valley Milk discount at 30000 units"]:
        results = hybrid.search(q, k=2)
        print(q, "->", [(texts[r.chunk_idx][:40], round(r.score, 4)) for r in results])
