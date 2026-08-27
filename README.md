# NeuZenAI RAG Assignment — Dairy Supply-Chain Q&A

A retrieval-augmented generation system over 8 mixed-format business documents
(CSV product catalog, 5 DOCX contracts/SOP/agreements, 1 PDF audit report),
evaluated against a 20-question seed set covering lookup, tabular, comparison,
synthesis, conflict-detection, and deliberately-unanswerable questions.

## Read This First: Sandbox vs Production

This project was built in a development sandbox **with no internet access** —
no `pip install` beyond a fixed base image, no Hugging Face model downloads, no
LLM API calls. Every module that needs a real embedding model, cross-encoder
reranker, or LLM is written against a clean interface (`Protocol` classes in
`src/retrieval.py` and `src/generation.py`) with the production implementation
written but unexecuted, and a clearly-labeled sandbox stand-in used to validate
that the actual logic — chunking, retrieval, fusion, guardrails, citation
formatting, abstention — works correctly end-to-end against the real corpus.

| Component | Sandbox (used here, fully tested) | Production (written, needs real env) |
|---|---|---|
| Embeddings | `TfidfEmbedder` (scikit-learn TF-IDF) | `sentence-transformers` + BAAI/bge-small-en-v1.5 |
| Reranker | `ExactMatchBoostReranker` (IDF-weighted exact-match) | BAAI/bge-reranker-base cross-encoder |
| Vector store | in-memory numpy matrix | Chroma |
| LLM | `TemplateLLMClient` (extractive stand-in, **not real NLG**) | Claude (`AnthropicLLMClient`) or GPT (`OpenAILLMClient`) |

**Every number in `EVALUATION_REPORT.md` is labeled sandbox-validation or
production** — never presented as final production quality. Swapping to
production is a one-line config change per component (see `config.yaml`), not
a rewrite; the harnesses in `evaluation/` run unchanged either way.

## Quick Start

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt   # sandbox subset installs fine offline-friendly;
                                    # production extras (sentence-transformers,
                                    # chromadb, anthropic/openai, fastapi) need internet

# CLI (works today, sandbox mode, no API key needed)
python src/pipeline.py "What is the maximum storage temperature for Whole Milk 1L (DF-1001)?"

# Run the demo set
python src/pipeline.py

# Full evaluation harnesses
python evaluation/retrieval_eval.py
python evaluation/generation_eval.py

# Tests
python tests/test_ingestion.py
python tests/test_router.py
python tests/test_guardrails.py
python tests/test_injection.py
# or: pytest tests/

# Production API (after pip installing fastapi/uvicorn + setting an API key)
export ANTHROPIC_API_KEY=...     # or OPENAI_API_KEY
uvicorn app:app --reload
```

## Repository Structure

```
neuzenai-rag/
├── data/raw/                    8 real corpus documents + eval_questions.csv (untouched)
│                                 + adversarial_test_document.docx (guardrail test fixture)
├── src/
│   ├── ingestion/
│   │   ├── csv_parser.py        product_catalog.csv -> 1 chunk per row
│   │   ├── docx_parser.py       contracts/SOP/agreements -> 1 chunk per Heading-1 section
│   │   │                        (table stays attached to its heading)
│   │   └── pdf_parser.py        audit report -> prose sections + 1 chunk per audit-log row
│   ├── retrieval.py             TF-IDF/BGE embedder, BM25, RRF hybrid fusion, reranker interface
│   ├── router.py                heuristic query classification + entity extraction + decomposition
│   ├── generation.py            grounding prompt, LLM client interface, citation formatting
│   ├── guardrails.py            schema-aware evidence check, injection scanner, numeric verifier
│   └── pipeline.py              wires everything together; also a working CLI
├── evaluation/
│   ├── retrieval_eval.py        Hit@K / MRR / diversity across 3 retrieval configurations
│   ├── generation_eval.py       abstention correctness / numeric grounding / injection hygiene
│   └── ground_truth.py          documented correction for the Q9 seed-answer inconsistency
├── tests/                       pytest-compatible; also directly runnable as scripts
├── config.yaml                  sandbox/production switches, all in one place
├── app.py                       minimal FastAPI wrapper (not runnable in this sandbox)
├── requirements.txt
├── ARCHITECTURE.md              design rationale, alternatives considered, trade-offs
└── EVALUATION_REPORT.md         real results + 5 concrete failure cases with fixes
```

**No `chunking.py`.** Chunk boundaries are defined during format-specific
parsing (CSV row, DOCX section+table, PDF section/row) because the corpus's
document structures are genuinely heterogeneous — a generic fixed-size or
recursive-character chunker applied afterward would risk splitting a heading
from its table or a pricing tier from the volume threshold that gives it
meaning, exactly the failures a naive chunker would produce on this specific
corpus. This was a deliberate decision, not a missing file.

## Corpus (verified, not assumed)

8 documents → **50 chunks total**. 20 seed questions, corrected category counts
(the originally-circulated plan miscounted — verified directly against
`eval_questions.csv`):

| Category | Count |
|---|---|
| Lookup | 8 |
| Tabular | 4 |
| Comparison | 3 |
| Synthesis | 2 |
| Conflict flag | 1 |
| Unanswerable | 2 |
| **Total** | **20** |

## Key Design Decisions (summary — full rationale in ARCHITECTURE.md)

- **No generic chunker** — format-specific parsing IS the chunking strategy.
- **Hybrid retrieval via Reciprocal Rank Fusion**, not a weighted score blend —
  BM25 and embedding scores are on incomparable scales; RRF needs no tuning.
- **Reranker implemented but disabled by default** — measured to regress Hit@5
  on this 50-chunk corpus (see Failure Case 3); kept as a config-toggleable
  component for when the corpus scales, not deleted.
- **Heuristic-first query routing**, LLM fallback only for ambiguous queries —
  this corpus has strong lexical signals (SKU codes, retailer/supplier names,
  comparison language) that don't need an LLM call to detect.
- **Abstention is schema-deterministic where possible, generation-time
  otherwise** — measured that retrieval score alone cannot distinguish
  answerable from unanswerable questions on this corpus (see
  EVALUATION_REPORT.md); a hard schema check catches the one case where we
  have complete structural knowledge (the CSV catalog), and the LLM's
  grounding instruction is the general-purpose fallback for unstructured
  sources, which the sandbox cannot fully verify without a real LLM.
- **Q9's seed expected-answer is self-contradictory** — documented and
  corrected in `evaluation/ground_truth.py`, original CSV left untouched.

## Known Limitations Going Into the Real Environment

1. All sandbox retrieval/reranking numbers are TF-IDF-based, not BGE — expect
   different (likely better) numbers with the real embedder; re-run
   `evaluation/retrieval_eval.py` unchanged after the config swap.
2. Abstention correctness for topically-adjacent-but-factually-absent
   questions (like Q15) depends on the real LLM actually following the
   grounding prompt's rule 6 — `TemplateLLMClient` cannot validate this since
   it has no semantic judgment at all. This must be re-verified with a real
   LLM before production use.
3. The prompt-injection test (`tests/test_injection.py`) proves the scanner
   correctly flags malicious content and the pipeline surfaces the flag — it
   does not prove a real LLM refuses to obey an injected instruction, only
   that the system prompt instructs it to. Re-run against a real LLM.
