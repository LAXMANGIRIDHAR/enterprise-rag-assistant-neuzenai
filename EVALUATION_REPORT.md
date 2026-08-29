# Evaluation Report — NeuZenAI RAG Assignment

**Read `README.md`'s "Sandbox vs Production" table before this report.** Every
number below was produced in a development sandbox with no internet access —
TF-IDF stands in for BGE embeddings, a token-overlap booster stands in for a
cross-encoder reranker, and a deterministic extractor stands in for a real LLM.
Every table is labeled accordingly. Nothing here is presented as final
production quality; the harnesses that produced these numbers run unchanged
against the real models once available (`config.yaml` is the only thing that
needs to change).

All numbers below are reproducible: `python evaluation/retrieval_eval.py`,
`python evaluation/generation_eval.py`, `python run_tests.py`.

## 1. Corpus (verified against the actual files, not assumed)

8 source documents → **50 chunks**. 20 seed questions with **corrected**
category counts (the originally-circulated plan miscounted; verified directly
against `eval_questions.csv`):

| Category | Count |
|---|---|
| Lookup | 8 |
| Tabular | 4 |
| Comparison | 3 |
| Synthesis | 2 |
| Conflict flag | 1 |
| Unanswerable | 2 |
| **Total** | **20** |

## 2. Retrieval Evaluation (sandbox: TF-IDF, not BGE — see label)

Three configurations measured against all 18 answerable questions (the 2
unanswerable ones are excluded from retrieval scoring — there is no correct
document to retrieve for them by design; they're scored under Generation below).

| Configuration | Hit@5 | MRR | Avg. source diversity@5 |
|---|---|---|---|
| A: TF-IDF lexical baseline (sandbox stand-in for BGE) | 1.000 | 0.917 | 3.06 |
| B: TF-IDF + BM25, RRF fusion (sandbox stand-in for BGE+BM25 hybrid) | 1.000 | 0.889 | 3.17 |
| C: B + ExactMatchBoostReranker (sandbox stand-in for BGE cross-encoder) | 0.944 | 0.941 | 2.72 |

**Interpretation, not just numbers**: Hit@5 = 1.0 for A and B isn't surprising
at 50 chunks — the bar it clears is low. The more informative result is that B's
MRR is *slightly lower* than A's, and C's Hit@5 actually *regresses* below both.
Both are explained below (Failure Cases 2 and 3), not just reported.

**Decision made from this data**: `reranker.enabled: false` in `config.yaml`.
Not because reranking is a bad idea in general, but because the only
implementation this sandbox can test measurably hurt retrieval quality on the
real corpus, and shipping it anyway would mean adding complexity with
proven-negative evidence sitting right next to it.

## 3. Generation-Side Evaluation (sandbox: TemplateLLMClient, not a real LLM)

Run through the **full pipeline** (router → retrieval → guardrails →
generation → guardrails) against all 20 questions.

| Metric | Result |
|---|---|
| Abstention correctness | **19/20** (Q15 incorrect — see Failure Case 4) |
| Numeric grounding (no fabricated numbers) | 20/20 |
| Injection flags on real corpus | 0/20 (correct — no adversarial content in the real 8 docs) |
| Mean latency | 1.8ms (TF-IDF/BM25 + template extraction only — **not** representative of production latency, which will be dominated by the real embedding call and LLM API round-trip) |

By category:

| Category | n | Abstention correct | Numeric OK |
|---|---|---|---|
| comparison | 3 | 100% | 100% |
| conflict_flag | 1 | 100% | 100% |
| lookup | 8 | 100% | 100% |
| synthesis | 2 | 100% | 100% |
| tabular | 4 | 100% | 100% |
| unanswerable | 2 | 50% | 100% |

**What this does and doesn't prove**: it proves the pipeline's mechanical
wiring — routing, retrieval, the schema-based guardrail, citation formatting,
numeric verification — executes correctly against real questions. It does
**not** prove real answer *quality* (faithfulness, completeness, phrasing) —
that requires a real LLM as generator and/or judge, which this sandbox has no
access to. Re-run `evaluation/generation_eval.py` unchanged after swapping
`TemplateLLMClient` for `AnthropicLLMClient`/`OpenAILLMClient` to get that.

## 4. Five Concrete Failure Cases

Deliberately a mix across layers (ingestion, retrieval, guardrails,
generation) rather than five variations on one theme.

### Failure Case 1 — PDF heading false-positive (ingestion)

- **What happened**: an early regex-based heading detector (`r"\d+\.\s+[A-Z]..."`)
  matched a line-wrapped sentence inside "Findings & Recommendations" that
  happened to start with "2. Per the Valley Milk Producers..." as if it were
  the report's real "2. Quality Hold & Discard Log" heading recurring —
  corrupting that section's boundary.
- **Root cause**: numbered body text and numbered section headings are
  visually and textually indistinguishable in flattened PDF text.
- **Fix**: switched to font-based heading detection — inspected `page.chars`
  directly and confirmed the report's 3 real section headings are uniquely
  12pt Helvetica-Bold, versus 9.5pt regular body text. Grouped words by font,
  not regex, before splitting.
- **Verified by**: `tests/test_ingestion.py::test_pdf_parser_uses_font_based_headings_not_regex`.

### Failure Case 2 — Audit-log date corruption (ingestion)

- **What happened**: dates in the table's narrow "Date" column wrap mid-value
  in the source PDF layout (`2026-04-11` renders as two lines); naive
  whitespace-collapsing turned the line break into a stray space
  (`2026-04-1 1`).
- **Fix**: a narrow, documented regex (`r"(\d{4}-\d{2}-\d) (\d)\b"`) targeting
  exactly this pattern, not a broad whitespace-stripping rule that could have
  corrupted unrelated fields.
- **Verified by**: `tests/test_ingestion.py::test_pdf_parser_dates_are_not_corrupted_by_cell_wrapping`.

### Failure Case 3 — Reranker regression, two layered causes (retrieval)

- **What happened**: enabling `ExactMatchBoostReranker` dropped Hit@5 from
  1.000 to 0.944 (Q5 lost its hit entirely).
- **Root cause, layer 1**: the query's bare digit `"3"` (from "3 hours") was
  treated as an exact-match-worthy token, but `"3"` also appears inside dozens
  of unrelated audit rows (`"3.5 hrs"`, dates containing `03`), so it boosted
  irrelevant chunks indiscriminately. **Fixed** by excluding bare single-digit
  numbers from the match pattern, keeping only multi-digit numbers, decimals,
  percentages, and ID patterns.
- **Root cause, layer 2** (found *after* fixing layer 1 — the regression
  persisted): the query's `"QA-014"` (from "per SOP-QA-014") matched 11 of 50
  chunks, because every audit finding cites the same one SOP — it's boilerplate,
  not a distinguishing identifier. **Attempted fix**: IDF-weight the boost so
  common tokens contribute almost nothing. **Result**: this reduced the boost's
  *magnitude* but not its *direction* — the correct SOP/catalog chunks for Q5
  don't contain the literal string `"QA-014"` at all (a document doesn't cite
  its own ID inline), so no amount of down-weighting the wrong-direction boost
  makes it point the right way.
- **Final decision**: don't ship this reranker as default (see `config.yaml`).
  This isn't a tunable-away problem — it's a structural limitation of
  literal-token matching, which a real semantic cross-encoder doesn't share
  (it judges relevance, not token overlap). That claim needs the real BGE
  reranker to actually verify, which this sandbox cannot do.

### Failure Case 4 — Abstention gap on Q15 (generation/guardrails)

- **What happened**: Q15 ("What is the penalty if MetroMart cancels a
  promotional week with less than 48 hours' notice?") is deliberately
  unanswerable — no such penalty clause exists anywhere in the corpus. The
  pipeline did not abstain; `TemplateLLMClient` returned a FreshMart
  promotional-discount sentence instead, purely on lexical overlap with
  "promotional"/"week"/"discount"-adjacent words.
- **Root cause**: `TemplateLLMClient` is a pure sentence-overlap extractor by
  design (see `generation.py` docstring) — it has no notion of "is this
  actually the answer," only "which retrieved sentence shares the most words
  with the question." The schema-aware guardrail only covers
  `product_catalog.csv`'s known schema (catches Q16), not general
  fact-absence in unstructured contract text.
- **What actually fixes this**: the system prompt's rule 6 ("if the required
  information is not present, say so explicitly") — a judgment only a real
  LLM can make. This is an honest, expected, and correctly-scoped limitation
  of the sandbox stand-in, not a design flaw in the guardrail architecture;
  it must be re-verified with a real LLM before production use (tracked in
  README's Known Limitations).

### Failure Case 6 — Generation-side text fragmentation and header leakage (found via Streamlit smoke test, generation)

- **Setup**: manually exercising `streamlit_app.py` with real questions (not
  part of the automated eval set) surfaced two distinct defects in the
  `TemplateLLMClient` answer-construction path that the automated tests
  didn't catch, because they operate on sentence-level text quality rather
  than retrieval correctness or abstention behavior.
- **Defect A — mid-sentence fragmentation**: a synthesis-category answer
  rendered the bullet *"250g), both sourced from Valley Milk Producers, each
  logged two threshold-exceeding excursions in Q2."* — a fragment, not a
  sentence. Root cause: `pdfplumber`'s `page.extract_text()` inserts a
  literal newline at every rendered line, including mid-sentence wraps (the
  source PDF renders *"...Mozzarella Shredded\n250g), both sourced..."*).
  `pdf_parser.py`'s `_clean_cell` already collapsed this inside table cells,
  but the prose section/preamble path only `.strip()`ed the text and left
  internal line-wrap newlines in place. `generation.py`'s `_split_sentences`
  treats `text.splitlines()` as sentence boundaries, so a single sentence
  silently split into two fragments, and the second fragment scored well
  enough against the query's vocabulary to be selected as if it were a
  standalone fact.
  **Fix**: added `_normalize_prose()` to `pdf_parser.py` (collapses
  mid-paragraph line wraps to spaces while preserving genuine blank-line
  paragraph breaks), applied to both the preamble and section-body text.
- **Defect B — chunk header text leaking into answers as fake facts**: a
  comparison-category answer included the bullet *"Shelf, Promotion &
  Returns Terms (Excerpt for Assignment Use)"* — a document subtitle, not a
  retrieved fact. Two compounding causes: (1) `_is_generic_metadata()`, an
  exact-string blacklist meant to filter this kind of content, was only
  invoked inside `_build_lookup_answer`, never inside
  `_build_comparison_answer` or `_build_synthesis_answer`; (2) every chunk's
  raw text is prefixed with a self-referential header the ingestion parsers
  add for readability (e.g. `"[stem] Section: 3. Spoilage & Returns
  Policy\n\n<body>"`), and the period after the section number (`"...Section:
  3."`) reads as a sentence boundary to `_split_sentences`, snapping
  `"Spoilage & Returns Policy"` off as its own fragment.
  **Fix**: moved the filtering into `_score_contexts()` (the single function
  all three answer-builders draw from) — chunks whose citation section is
  `Preamble`/`Header` are excluded before any sentence is scored, and the
  redundant `[stem] Section: ...` header line is stripped from each chunk's
  text before splitting, rather than being caught (unreliably) after the
  fact by exact-string matching.
- **Verification**: re-ran the exact questions that exposed both defects —
  answers are now complete sentences with no header fragments. Re-ran the
  full test suite (22/22 pass) and both eval scripts (retrieval and
  generation numbers unchanged within noise — see below for the one test
  that needed adjusting, not because the guardrail broke, but because the
  fix itself changed).
- **A third finding, worth stating plainly**: fixing Defect A (which changes
  the *text* of every PDF-derived chunk, since the whole corpus shares one
  TF-IDF/embedding fit) shifted retrieval rankings slightly across the board.
  This broke `test_pipeline_surfaces_injection_flag_when_adversarial_doc_is_in_context`
  — not because `scan_for_injection()` stopped detecting the malicious
  paragraph (verified independently: it still flags it correctly in
  isolation), but because that one hand-tuned query no longer retrieved the
  malicious chunk into an unconstrained top-k. The test's own docstring had
  already flagged this setup as fragile before this fix. Rather than leave a
  real bug fix blocked by an overfit test, the test now pins retrieval to the
  document under test via `metadata_filter={"source":
  "adversarial_test_document.docx"}`, which is what it's actually trying to
  verify (does the guardrail fire when the malicious chunk *is* in context)
  rather than gambling on unconstrained ranking. This is a small but real
  example of the kind of coupling that's easy to miss in a RAG system: a
  parsing fix in one document type can move retrieval rankings for unrelated
  documents, because they share an embedding space.

## 5. Summary — What's Actually Proven vs What Needs the Real Environment

| Claim | Status |
|---|---|
| Ingestion correctly preserves structure across CSV/DOCX/PDF | ✅ Proven (real corpus, 3 real bugs found and fixed — 2 at ingestion, 1 downstream fragmentation) |
| Hybrid retrieval wiring, RRF fusion, metadata filtering | ✅ Proven (real corpus, real questions) |
| Reranker interface works; the specific sandbox reranker regresses quality | ✅ Proven — and **used** to make a real decision (disabled by default) |
| Heuristic router classification and decomposition | ✅ Proven (unit tests + demo queries) |
| Schema-aware abstention (Q16-style) | ✅ Proven |
| Generation-time abstention judgment (Q15-style) | ⚠️ **Needs real LLM** — sandbox stand-in cannot validate this |
| Injection scanner correctness | ✅ Proven (independently, and via a corrected retrieval-pinned test) |
| Real LLM actually resists injected instructions | ⚠️ **Needs real LLM** — not testable with the stand-in |
| Retrieval quality with real BGE embeddings | ⚠️ **Needs real environment** — TF-IDF numbers are a lower bound, not final |
| Answer faithfulness / relevance (RAGAS-style) | ⚠️ **Needs real LLM as generator or judge** — not attempted here, would be fabricated if reported |
| Generation-side sentence quality (no fragments, no header leakage) | ✅ Proven (manual Streamlit smoke test caught what automated tests didn't; both defects fixed and re-verified) |

## 6. Next Steps (in order, once the real environment is available)

1. Swap `config.yaml`'s `embedder.provider` to `bge`, re-run `retrieval_eval.py` unchanged.
2. Swap `llm.provider` to `anthropic` or `openai`, re-run `generation_eval.py` unchanged — this is when Failure Case 4 and 5's real-LLM gaps get closed.
3. Re-evaluate the reranker with `reranker.provider: bge_cross_encoder` before deciding whether to flip `reranker.enabled` to `true` — don't assume the sandbox's negative result generalizes to a real cross-encoder.
4. Add faithfulness/answer-relevance scoring (RAGAS or an LLM-as-judge harness) once a real LLM is available to either generate or judge.
