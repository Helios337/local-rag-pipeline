from rag_pipeline.models import FALLBACK_ANSWER, Answer, RetrievedChunk
from rag_pipeline.validation import downgrade, validate_answer

REFUND_TEXT = "Refunds are returned to the original payment method within 5 to 10 business days."


def _results(doc_id: str = "D1", text: str = REFUND_TEXT) -> list[RetrievedChunk]:
    return [RetrievedChunk(doc_id, "Refund policy", text, 9.0, 1, 0)]


def _answer(text: str, citations: list[str], used_fallback: bool = False, docs: list[str] | None = None) -> Answer:
    return Answer("Q1", "How long do refunds take?", docs or ["D1"], text, citations, used_fallback)


def test_grounded_answer_passes():
    assert validate_answer(_answer("Refunds are returned to the original payment method. [D1]", ["D1"]), _results()) == []


def test_answer_without_citations_fails():
    issues = validate_answer(_answer("Refunds are returned to the original payment method.", []), _results())
    assert any("no citations" in issue for issue in issues)


def test_citation_outside_retrieval_fails():
    issues = validate_answer(_answer("Refunds are returned within 5 days. [D9]", ["D9"]), _results())
    assert any("not present in retrieval" in issue for issue in issues)


def test_unsupported_number_fails():
    issues = validate_answer(_answer("Refunds are returned within 3 business days. [D1]", ["D1"]), _results())
    assert any("unsupported number" in issue for issue in issues)


def test_unsupported_date_fails():
    results = _results(text="Refunds are returned after the review.")
    issues = validate_answer(_answer("Refunds are returned on 2026-03-01. [D1]", ["D1"]), results)
    assert any("unsupported date" in issue for issue in issues)


def test_unsupported_policy_term_fails():
    issues = validate_answer(_answer("Support must approve every refund. [D1]", ["D1"]), _results())
    assert any("unsupported policy term" in issue for issue in issues)


def test_untraceable_wording_fails():
    issues = validate_answer(
        _answer("Customers receive store credit instantly in most regions. [D1]", ["D1"]), _results()
    )
    assert any("not traceable" in issue for issue in issues)


def test_malformed_fallback_fails():
    answer = _answer(FALLBACK_ANSWER, ["D1"], used_fallback=True)
    issues = validate_answer(answer, _results())
    assert any("must not cite" in issue for issue in issues)


def test_fallback_text_must_be_exact():
    answer = _answer("I could not find enough evidence.", [], used_fallback=True)
    issues = validate_answer(answer, _results())
    assert any("exactly INSUFFICIENT_EVIDENCE" in issue for issue in issues)


def test_downgrade_produces_clean_fallback():
    failed = _answer("Refunds are returned within 3 business days. [D1]", ["D1"])
    final = downgrade(failed, ["unsupported number in answer: 3"])
    assert final.answer == FALLBACK_ANSWER
    assert final.citations == []
    assert final.used_fallback is True
    assert final.retrieved_doc_ids == ["D1"]
    assert validate_answer(final, _results()) == []
