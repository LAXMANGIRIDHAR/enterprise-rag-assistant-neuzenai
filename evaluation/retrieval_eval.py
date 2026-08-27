"""
Retrieval-quality evaluation across three configurations, measured against the
real 20-question eval set.

SANDBOX vs PRODUCTION -- read this before quoting any number from this script.

    Sandbox (this environment, no internet access):
        A: TF-IDF (lexical) baseline           -- stand-in for BGE dense retrieval
        B: TF-IDF + BM25, RRF fusion           -- stand-in for BGE + BM25 hybrid
        C: B + ExactMatchBoostReranker         -- stand-in for B + BGE cross-encoder reranker

    Production (real environment, run this same script after swapping the
    Embedder/Reranker implementations -- no other code changes needed):
        A: BGE dense retrieval
        B: BGE + BM25, RRF fusion
        C: B + BGE cross-encoder reranker (BAAI/bge-reranker-base)

Every number below is a SANDBOX VALIDATION result: proof the retrieval interfaces,
RRF fusion, reranking hook, and evaluation harness itself are correct -- not a
claim about final production retrieval quality, which requires the real BGE
models. Re-run this unchanged script in the production environment for that.

Metrics:
- Hit@K: did at least one retrieved chunk (top K) come from a document listed in
  the question's ground-truth source_documents? Document-level, since the seed
  corpus doesn't provide chunk-level ground truth.
- MRR: 1/rank of the first hit, averaged (0 if no hit). Rewards finding the right
  document EARLY, not just within K.
- Source diversity @K: number of distinct source documents among the top-K
  chunks, averaged across questions. Diagnostic only (not a quality score by
  itself) -- low diversity on a multi-document question is a signal worth
  investigating, not something to blindly optimize toward a target number.

The two "unanswerable" questions (ids 15, 16) are excluded -- there is no correct
document to retrieve for them by design; they belong in the generation-evaluation
script (did the system correctly abstain), not here.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent.parent / "src" / "ingestion"))

from csv_parser import parse_product_catalog
from docx_parser import parse_docx, DOC_TYPE_MAP
from pdf_parser import parse_audit_pdf
from retrieval import (
    BM25Index, DenseIndex, ExactMatchBoostReranker, HybridRetriever,
    IdentityReranker, TfidfEmbedder,
)

DATA_DIR = Path(__file__).parent.parent / "data" / "raw"


def build_corpus():
    chunks = []
    chunks += parse_product_catalog(DATA_DIR / "product_catalog.csv")
    for fname in DOC_TYPE_MAP:
        chunks += parse_docx(DATA_DIR / fname)
    chunks += parse_audit_pdf(DATA_DIR / "quality_audit_report_q2_2026.pdf")
    return chunks


def evaluate_config(chunks, questions_df, use_bm25: bool, reranker=None, k: int = 5):
    texts = [c.text for c in chunks]
    dense = DenseIndex(TfidfEmbedder())
    dense.build(texts)
    bm25 = BM25Index()
    bm25.build(texts)
    hybrid = HybridRetriever(dense, bm25)
    reranker = reranker or IdentityReranker()

    rows = []
    for _, q in questions_df.iterrows():
        if "none" in str(q["source_documents"]).lower():
            continue  # unanswerable -- see module docstring

        expected_docs = {d.strip() for d in q["source_documents"].split("+")}
        candidates = hybrid.search(q["question"], k=max(k, 10), use_bm25=use_bm25)
        reranked = reranker.rerank(q["question"], candidates, texts)[:k]

        retrieved_docs = [chunks[r.chunk_idx].metadata["source"] for r in reranked]
        unique_sources = len(set(retrieved_docs))

        hit_rank = None
        for rank, doc in enumerate(retrieved_docs, start=1):
            if doc in expected_docs:
                hit_rank = rank
                break

        rows.append({
            "id": q["id"], "category": q["category"],
            "hit": hit_rank is not None, "rank": hit_rank,
            "unique_sources": unique_sources,
            "expected_docs": expected_docs, "retrieved_docs": retrieved_docs,
        })

    results_df = pd.DataFrame(rows)
    hit_at_k = results_df["hit"].mean()
    mrr = results_df["rank"].apply(lambda r: 1 / r if r else 0).mean()
    avg_diversity = results_df["unique_sources"].mean()
    return results_df, hit_at_k, mrr, avg_diversity


def main():
    chunks = build_corpus()
    questions_df = pd.read_csv(DATA_DIR / "eval_questions.csv")
    n_unanswerable = questions_df["source_documents"].str.lower().str.contains("none").sum()
    print(f"Corpus: {len(chunks)} chunks | Questions: {len(questions_df)} "
          f"({n_unanswerable} unanswerable, excluded from retrieval scoring)\n")

    configs = [
        ("A: TF-IDF lexical baseline (sandbox stand-in for BGE)", dict(use_bm25=False, reranker=None)),
        ("B: TF-IDF + BM25, RRF fusion (sandbox stand-in for BGE+BM25 hybrid)", dict(use_bm25=True, reranker=None)),
        ("C: B + ExactMatchBoostReranker (sandbox stand-in for BGE cross-encoder)", dict(use_bm25=True, reranker=ExactMatchBoostReranker())),
    ]

    all_results = {}
    summary_rows = []
    for name, kwargs in configs:
        print("=" * 78)
        print(name)
        print("=" * 78)
        results_df, hit, mrr, diversity = evaluate_config(chunks, questions_df, **kwargs)
        print(f"Hit@5: {hit:.3f}   MRR: {mrr:.3f}   Avg. source diversity@5: {diversity:.2f}\n")
        all_results[name] = results_df
        summary_rows.append({"Configuration": name, "Hit@5": round(hit, 3),
                              "MRR": round(mrr, 3), "AvgDiversity@5": round(diversity, 2)})

    print("=" * 78)
    print("PER-QUESTION RANK CHANGES: A vs B vs C")
    print("=" * 78)
    names = list(all_results.keys())
    merged = all_results[names[0]][["id", "category", "rank"]].rename(columns={"rank": "rank_A"})
    merged = merged.merge(all_results[names[1]][["id", "rank"]].rename(columns={"rank": "rank_B"}), on="id")
    merged = merged.merge(all_results[names[2]][["id", "rank"]].rename(columns={"rank": "rank_C"}), on="id")
    changed = merged[(merged["rank_A"] != merged["rank_B"]) | (merged["rank_B"] != merged["rank_C"])]
    if changed.empty:
        print("No questions changed rank across any configuration.")
    else:
        print(changed.to_string(index=False))

    print()
    print("=" * 78)
    print("SUMMARY TABLE (SANDBOX VALIDATION RESULTS -- NOT production BGE numbers)")
    print("=" * 78)
    print(pd.DataFrame(summary_rows).to_string(index=False))

    return all_results, summary_rows


if __name__ == "__main__":
    main()
