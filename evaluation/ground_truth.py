"""
Ground-truth normalization for a documented seed inconsistency.

The original eval_questions.csv (data/raw/, untouched) is never edited. This
module documents ONE known issue in its expected_answer text and provides the
corrected reference used by automated scoring, so the scorer doesn't either
falsely fail a correct system or falsely reward a wrong one against a
self-contradictory ground truth string.

Traceability: data/raw/eval_questions.csv (original, untouched)
              -> evaluation/ground_truth.py (this file, documents + corrects)
              -> evaluation/*_eval.py (consumes the corrected reference)
"""

KNOWN_SEED_ANSWER_ISSUES = {
    9: {
        "question": "Which supplier offers a better pricing discount at 30,000 units/month "
                     "volume — DairyFresh Cooperative or Valley Milk Producers?",
        "issue": (
            "The seed expected_answer text opens by naming DairyFresh Cooperative as the "
            "answer and its 4% Tier 2 discount, then in the same string goes on to note "
            "that Valley Milk Producers' Tier 3 (7%) is actually larger at 30,000 units -- "
            "i.e. the answer contradicts its own opening clause."
        ),
        "corrected_reference": (
            "Valley Milk Producers offers the larger discount at 30,000 units/month: "
            "7% (Tier 3, >25,000 units) versus DairyFresh Cooperative's 4% (Tier 2, "
            "10,000-50,000 units)."
        ),
        "verified_against": (
            "Confirmed directly against both contracts' pricing tier tables: "
            "supplier_contract_dairyfresh.docx Tier 2 = 10,000-50,000 units -> 4%; "
            "supplier_contract_valleymilk.docx Tier 3 = >25,000 units -> 7%."
        ),
    },
}


def get_reference_answer(question_id: int, original_expected_answer: str) -> str:
    """Returns the reference answer to score against: the corrected version for
    known-flawed rows, the original untouched text otherwise."""
    issue = KNOWN_SEED_ANSWER_ISSUES.get(question_id)
    if issue:
        return issue["corrected_reference"]
    return original_expected_answer


def is_known_issue(question_id: int) -> bool:
    return question_id in KNOWN_SEED_ANSWER_ISSUES


if __name__ == "__main__":
    for qid, issue in KNOWN_SEED_ANSWER_ISSUES.items():
        print(f"Q{qid}: {issue['question']}")
        print(f"  Issue: {issue['issue']}")
        print(f"  Corrected reference: {issue['corrected_reference']}")
        print(f"  Verified against: {issue['verified_against']}")
