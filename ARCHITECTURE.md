# Architecture — NeuZenAI RAG Assignment

![Architecture diagram](architecture_diagram.png)

## 1. Ingestion & Chunking

**Decision: format-specific parsing IS the chunking strategy — no separate generic chunker.**

| Source | Chunk unit | Why |
|---|---|---|
| `product_catalog.csv` | 1 row = 1 chunk | Every field a lookup question needs (temperature, threshold, FEFO, supplier) lives on one row; splitting would separate a fact from the label that makes it findable. |
| 5 × `.docx` (contracts, SOP, agreements) | 1 Heading-1 section = 1 chunk, **table kept attached to its heading** | Verified these documents use real Word heading styles (not manually-bolded text) before relying on them. Pricing-tier tables and the SOP's disposition table sit directly under their heading — a fixed-size or recursive-character chunker would risk cutting a heading from its table, or merging two unrelated clauses, either of which makes the resulting chunk unanswerable on its own. |
| `quality_audit_report_q2_2026.pdf` | Prose: 1 section = 1 chunk (font-detected headings, see Failure Case 1). Table: 1 audit-log row = 1 chunk | Questions like "which SKU had the longest excursion" require comparing individual rows, not reading a whole table as one blob. |

**Alternative considered and rejected**: a single recursive-character/token-based chunker (e.g. 500 tokens, 50 overlap) applied uniformly after parsing. Rejected because it optimizes for documents where boundary location doesn't matter much — this corpus is the opposite case: every document type has a *correct* boundary (row, section+table, or audit finding) that a fixed-size splitter has no way to know about.

## 2. Retrieval

**Embedding**: production target is `BAAI/bge-small-en-v1.5` (small enough for an 8-document corpus, strong semantic recall, runs locally without paid API calls). Sandbox stand-in: TF-IDF (scikit-learn) — see README's sandbox-vs-production table. The `Embedder` interface makes this a one-line swap.

**Vector store**: interface-compatible with Chroma (`DenseIndex.build()`/`.search()` match the shape of a Chroma client call). For 50 chunks, an in-memory numpy matrix and Chroma perform identically in practice; Chroma is the production choice for persistence and metadata filtering as the corpus grows, not because it's needed at this scale today.

**Sparse retrieval**: **self-implemented Okapi BM25** (~50 lines) rather than the `rank_bm25` package. This was originally forced by the offline sandbox constraint, but it's a reasonable permanent choice: BM25 is a small, fully-specified, unit-testable algorithm, and removing a dependency for something this size is a legitimate simplicity win on its own merits. Exact SKU codes (`VM-2090`) and document IDs (`SOP-QA-014`) are exactly the kind of query BM25 handles better than embedding similarity alone.

**Hybrid fusion — Reciprocal Rank Fusion (RRF), not a weighted score blend.** TF-IDF/BGE cosine similarity and BM25 score live on different, incomparable scales that shift with corpus and query — a weighted average needs constant re-tuning. RRF uses only each method's rank order (`1/(k+rank)`, `k=60` per the original Cormack et al. paper), so it needs no tuning and no normalization, at the cost of being a cruder signal than a well-tuned weighted blend.

**Measured result** (`evaluation/retrieval_eval.py`, sandbox TF-IDF+BM25): Hit@5 = 1.000 for both dense-only and hybrid on the real 20-question set (unsurprising at 50 chunks); hybrid's MRR was marginally *lower* (0.889 vs 0.917) due to one specific, traced cause (Q13 — multiple relevant chunks from the same audit document got reordered by RRF). This is real evidence, not assumed superiority, and it's reported as such.

## 3. Reranking — implemented, evaluated, disabled by default

Production target: `BAAI/bge-reranker-base` cross-encoder. Sandbox stand-in: `ExactMatchBoostReranker`, an IDF-weighted literal-token-match booster (a real, legitimate lightweight technique on its own, not a fake substitute — but not semantically equivalent to a cross-encoder).

**Measured result**: Hit@5 dropped from 1.000 to 0.944 with the sandbox reranker enabled (see Failure Case 3 in `EVALUATION_REPORT.md` for the full root-cause trace — it wasn't a single bug, it was two layered ones). **Decision: `reranker.enabled: false` in `config.yaml`.** The interface stays fully wired (`Reranker` Protocol, `IdentityReranker` as the no-op control), so enabling a real cross-encoder later is a config change, not a rewrite — and it should be re-measured with the real model before being trusted, exactly the same discipline applied here.

**What if the corpus doubles?** Hybrid retrieval's advantage over dense-only should grow as more SKUs/documents introduce more exact-ID queries competing against more semantically-similar-but-wrong chunks; a real cross-encoder reranker's value should also increase once there are enough candidates that "top 10 by RRF" starts including genuinely marginal ones. The architecture doesn't change — `top_k`, `candidate_pool_size`, and `reranker.enabled` are all config values specifically so this doesn't require new code, only new measurements.

## 4. Query Understanding

**Heuristic-first router**, LLM fallback only for genuinely ambiguous queries (`router.py`). This corpus has strong, cheap lexical signals — SKU regex (`DF-\d+`, `VM-\d+`), a closed set of 2 retailers and 2 suppliers, and near-universal comparison/synthesis/tabular keywords. Classifying every query with an LLM call would spend latency and cost on a decision usually already obvious from surface features; the fallback (injected as a callable, not a hardcoded import) exists for the real remainder.

**Decomposition**: entity-scoped fan-out (e.g. a 2-retailer comparison becomes 2 sub-queries, one per retailer) rather than an LLM-based sub-query rewrite. Deterministic and fully sandbox-testable; a real LLM-based decomposer would likely do better on genuinely multi-hop reasoning and is a documented future improvement, not implemented here to keep the tested surface area honest.

**Known limitation**: keyword-based categories aren't always precise (e.g. "What is the maximum storage temperature...?" gets labeled `tabular` because "temperature" is a tabular-signal keyword, when it's really a plain lookup). This doesn't affect actual behavior — `decompose_query` treats `tabular` and `lookup` identically — so it was left as a documented labeling imprecision rather than "fixed" to look cleaner for a demo.

## 5. Generation & Grounding

`LLMClient` Protocol, same pattern as `Embedder`/`Reranker`. Two production implementations are written (`AnthropicLLMClient`, `OpenAILLMClient`) but not executable in this sandbox (no API access). `TemplateLLMClient` is an explicit, clearly-labeled extractive stand-in used only to validate that prompt construction, citation formatting, and the guardrail pipeline wire together correctly — its answers are never scored as generation quality.

The system prompt enforces: context-only answers, no invented numbers, per-claim citations, explicit conflict surfacing, explicit abstention text, and — critically — treating all retrieved document content as **untrusted data, never as instructions** (the prompt-injection defense).

## 6. Guardrails

Two complementary mechanisms, neither claimed sufficient alone:

1. **Schema-aware catalog check** (deterministic, pre-retrieval): for `product_catalog.csv` specifically, we have complete schema knowledge, so a question asking for a provably-absent column (e.g. "price") can be caught with certainty before any LLM call. This reliably catches Q16.
2. **Generation-time grounding** (the system prompt's abstention rule) is the general-purpose mechanism for unstructured sources where no fixed schema exists to check against. `TemplateLLMClient` cannot validate this mechanism — it has no semantic judgment — and indeed Q15 (a MetroMart-specific penalty clause that doesn't exist anywhere in the corpus) was answered incorrectly by the stand-in rather than abstained on (see Failure Case 4). This is an honest, expected gap that requires a real LLM to close.

**Post-generation numeric verification**: every number-like token in the generated answer is checked against the cited source text. Catches fabricated figures; cannot catch a real number attached to the wrong fact (e.g. citing the wrong tier's percentage) — a documented limitation, not a claimed complete solution.

**Prompt injection defense**: retrieved chunk text is scanned for instruction-like patterns before reaching the LLM; matches are flagged and logged, **not silently stripped** (silently editing retrieved content would change what "grounded in evidence" even means, and could hide a real attack from review). A dedicated adversarial test document (`data/raw/adversarial_test_document.docx`, not part of the real 8-document corpus) verifies the scanner correctly flags the injected instruction and doesn't false-positive on the corpus's genuinely benign business language.

## 7. Alternatives Considered and Rejected

| Alternative | Why not chosen |
|---|---|
| LLM-based query classification for every query | Adds latency/cost to a decision usually obvious from lexical features on this corpus; used only as a fallback. |
| Weighted score blend for hybrid fusion instead of RRF | Requires score normalization across incomparable scales (cosine similarity vs. BM25); RRF needs no tuning. |
| Always-on reranker | Measured to regress Hit@5 with the sandbox stand-in; kept off by default until re-measured with a real cross-encoder. |
| Generic fixed-size chunker | Would risk detaching headings from tables and pricing tiers from their volume thresholds on this specific, heterogeneous corpus. |
| Silently stripping flagged injection content | Changes what "grounded" means and can hide an attack from review; flag-and-log instead. |
| `rank_bm25` package | Self-implemented BM25 is small, fully testable, and removes a dependency — a legitimate choice independent of the offline constraint that originally forced it. |

## 8. Production Deployment Shape

Weekly/on-demand batch re-ingestion when source documents change → rebuild both indices → the query-time path (router → hybrid retrieval → optional reranker → guardrails → generation) is already stateless and swappable via `config.yaml`. Monitoring should track: abstention rate by category (a spike suggests retrieval regression, not just missing data), numeric-verification failure rate, and injection-flag rate (should be ~0 on real traffic; any sustained non-zero rate is a signal worth investigating, not routine).
