"""
Generation-side evaluation, run against all 20 real questions through the FULL
pipeline (router -> retrieval -> guardrails -> generation -> guardrails).

USES the configured LLM provider (Ollama by default). This script measures
functional generation/guardrail properties; it does not by itself provide a
RAGAS-style semantic quality score.

  - Abstention correctness: did Q15/Q16 (the two designed-unanswerable questions)
    actually abstain, and did the 18 answerable questions NOT incorrectly abstain?
  - Numeric grounding: for every answer that contains a number, does it pass
    verify_numeric_claims (i.e. is every number traceable to cited evidence)?
  - Injection flag hygiene: zero injection flags expected across the real 8-
    document corpus (no adversarial content in it) -- any flag here would be a
    real problem worth investigating, not expected/normal.

It does NOT measure faithfulness or answer relevance in the RAGAS sense (does
the answer actually read as correct, complete, well-phrased) -- that requires a
real LLM as either the generator or the judge, and this sandbox has neither.
Re-run this script unchanged in the production environment (swap TemplateLLMClient
for AnthropicLLMClient/OpenAILLMClient) to get those numbers for real.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import pandas as pd

# ---------------------------------------------------------------------------
# Project root
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent

sys.path.insert(0, str(PROJECT_ROOT))


# ---------------------------------------------------------------------------
# Project imports
# ---------------------------------------------------------------------------

from evaluation.ground_truth import (
    get_reference_answer,
    is_known_issue,
)

from src.pipeline import RagPipeline


DATA_DIR = (
    PROJECT_ROOT
    / "data"
    / "raw"
)


def main():
    pipeline = RagPipeline()
    questions_df = pd.read_csv(DATA_DIR / "eval_questions.csv")

    rows = []
    t_start = time.time()
    for _, q in questions_df.iterrows():
        is_unanswerable = "none" in str(q["source_documents"]).lower()
        t0 = time.time()
        resp = pipeline.answer(q["question"])
        latency_ms = (time.time() - t0) * 1000

        reference = get_reference_answer(q["id"], q["expected_answer"])

        abstention_correct = (resp.abstained == is_unanswerable)

        rows.append({
            "id": q["id"],
            "category": q["category"],
            "question": q["question"],
            "is_unanswerable": is_unanswerable,
            "abstained": resp.abstained,
            "abstention_correct": abstention_correct,
            "numeric_check_passed": resp.numeric_check_passed,
            "unsupported_claims": resp.unsupported_claims if hasattr(resp, "unsupported_claims") else resp.unsupported_numeric_claims,
            "injection_flags": len(resp.injection_flags),
            "latency_ms": round(latency_ms, 1),
            "known_seed_issue": is_known_issue(q["id"]),
            "answer_preview": resp.answer[:100],
        })

    total_time = time.time() - t_start
    results_df = pd.DataFrame(rows)

    print("=" * 78)
    print(f"GENERATION-SIDE EVALUATION — {len(results_df)} questions, "
          f"{total_time:.2f}s total ({total_time/len(results_df)*1000:.0f}ms/question avg)")
    print("RUN using the configured LLM provider from config.yaml")
    print("Default provider: Ollama (see config.yaml and src/generation.py).")
    print("=" * 78)

    print("\n--- Abstention correctness ---")
    print(f"Correct: {results_df['abstention_correct'].sum()}/{len(results_df)}")
    incorrect = results_df[~results_df["abstention_correct"]]
    if not incorrect.empty:
        print("Incorrect cases:")
        print(incorrect[["id", "is_unanswerable", "abstained", "question"]].to_string(index=False))

    print("\n--- Numeric grounding ---")
    print(f"Passed: {results_df['numeric_check_passed'].sum()}/{len(results_df)}")
    failed_numeric = results_df[~results_df["numeric_check_passed"]]
    if not failed_numeric.empty:
        print("Failed cases:")
        print(failed_numeric[["id", "unsupported_claims", "answer_preview"]].to_string(index=False))

    print("\n--- Injection flag hygiene (expect 0 across real corpus) ---")
    total_flags = results_df["injection_flags"].sum()
    print(f"Total flags across real corpus: {total_flags} "
          f"({'OK, none expected' if total_flags == 0 else 'INVESTIGATE'})")

    print("\n--- Latency ---")
    print(f"Mean: {results_df['latency_ms'].mean():.1f}ms  "
          f"Median: {results_df['latency_ms'].median():.1f}ms  "
          f"Max: {results_df['latency_ms'].max():.1f}ms")
    print("(Latency includes TF-IDF/BM25 retrieval plus the configured LLM call. "
          "Ollama latency depends on the local model, hardware, prompt size, "
          "and generated output length.)")

    print("\n--- By category ---")
    cat_summary = results_df.groupby("category").agg(
        n=("id", "count"),
        abstention_correct=("abstention_correct", "mean"),
        numeric_ok=("numeric_check_passed", "mean"),
    ).round(3)
    print(cat_summary.to_string())

    print("\n--- Known seed issues applied ---")
    for _, row in results_df[results_df["known_seed_issue"]].iterrows():
        print(f"Q{row['id']}: ground truth normalized per evaluation/ground_truth.py")

    return results_df


if __name__ == "__main__":
    main()
