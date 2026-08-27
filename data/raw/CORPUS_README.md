# Starter Corpus — AI Engineer RAG Technical Assignment

This is the starter document set referenced in Section 1 of the assignment brief
("AI_Engineer_RAG_Technical_Assignment.pdf"). It is a small, deliberately messy,
synthetic corpus for a dairy distributor supplying retail chains — mixed formats,
cross-document conflicts, and a couple of unanswerable questions included on purpose.

## Files

| File | Format | What it is |
|---|---|---|
| `product_catalog.csv` | CSV | SKU-level specs: shelf life, storage temps, FEFO flag, supplier |
| `cold_chain_quality_sop.docx` | DOCX | Temperature/disposition policy, recall protocol, spoilage-credit policy |
| `supplier_contract_dairyfresh.docx` | DOCX | Supplier agreement — MOQ, pricing tiers, delivery SLA/penalty |
| `supplier_contract_valleymilk.docx` | DOCX | Second supplier agreement with different terms (for comparison questions) |
| `retailer_agreement_freshmart.docx` | DOCX | Retailer terms — shelf space, promo calendar, 100% returns policy |
| `retailer_agreement_metromart.docx` | DOCX | Second retailer with a conflicting returns/credit policy |
| `warehouse_logistics_manual.docx` | DOCX | Receiving, FEFO rotation, damage handling, delivery windows |
| `quality_audit_report_q2_2026.pdf` | PDF | Quarterly audit with a findings table (temperature excursions, repeat offenders) |
| `eval_questions.csv` | CSV | 20 ground-truth Q&A pairs (lookup / tabular / synthesis / comparison / **unanswerable**) tagged by category and source document(s) — use this as the seed for the required evaluation harness (Section 5 of the brief) |

## Notes for whoever runs the assignment

- Two questions in `eval_questions.csv` (ids 15, 16) are intentionally **unanswerable**
  from this corpus — they test whether the candidate's system abstains instead of
  hallucinating a number. Do not "fix" them by adding the missing facts elsewhere.
- Two SKUs (VM-2090, VM-2033) are wired to be flagged as repeat offenders across
  the audit report and the Valley Milk Producers contract's corrective-action clause —
  this is the multi-document synthesis test case.
- The FreshMart vs. MetroMart returns policies, and their tension with the SOP's
  standard 2% exposure cap, are the conflicting-source test case.
- All content is synthetic and safe to share externally with candidates.
