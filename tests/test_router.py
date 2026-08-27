import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from router import classify_query, decompose_query


def test_sku_lookup_detected():
    a = classify_query("How many hours can Cottage Cheese 400g (VM-2090) stay above threshold?")
    assert "VM-2090" in a.skus


def test_comparison_detects_both_retailers():
    a = classify_query("Compare FreshMart and MetroMart returns policies.")
    assert a.category == "comparison"
    assert set(a.retailers) == {"FreshMart", "MetroMart"}
    subs = decompose_query(a)
    assert len(subs) == 2


def test_conflict_takes_priority_over_comparison_language():
    a = classify_query("Does FreshMart's returns policy conflict with standard company policy?")
    assert a.category == "conflict"


def test_synthesis_detected_for_multi_entity_query():
    a = classify_query("Does the Valley Milk Producers contract trigger corrective action based on Q2 audit findings?")
    assert a.category == "synthesis"
    assert "Valley Milk Producers" in a.suppliers or "Valley Milk" in a.suppliers


def test_llm_fallback_used_when_heuristic_is_ambiguous():
    calls = []

    def fake_llm(query):
        calls.append(query)
        return "lookup"

    a = classify_query("Tell me something interesting.", llm_fallback=fake_llm)
    assert a.confidence == "llm_fallback"
    assert calls == ["Tell me something interesting."]


def test_no_fallback_provided_defaults_safely_rather_than_crashing():
    a = classify_query("Tell me something interesting.")
    assert a.category == "lookup"
    assert a.confidence == "heuristic_default"


if __name__ == "__main__":
    test_sku_lookup_detected()
    test_comparison_detects_both_retailers()
    test_conflict_takes_priority_over_comparison_language()
    test_synthesis_detected_for_multi_entity_query()
    test_llm_fallback_used_when_heuristic_is_ambiguous()
    test_no_fallback_provided_defaults_safely_rather_than_crashing()
    print("All router tests passed.")
