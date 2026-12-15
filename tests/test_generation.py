from rag_pipeline.generation import generate_answer
from rag_pipeline.models import LIMITATION_PREFIX, Answer, Document, Query
from rag_pipeline.retrieval import build_index, retrieve

PASSWORD_DOC = Document(
    "kb-pass",
    "Password reset",
    "To reset your password, open the sign-in page and choose Forgot password. "
    "A reset link is sent within 15 minutes and expires after 24 hours.",
)
REFUND_DOC = Document(
    "kb-refund",
    "Refund windows",
    "The refund window depends on your plan. "
    "Monthly plans can request a refund within 7 days of a charge. "
    "Annual plans can request a refund within 30 days of a charge.",
)
EXPORT_DOC = Document(
    "kb-export",
    "Data export",
    "Account owners can export account data from Settings, then Data, then Export. "
    "Exports larger than 5 GB take up to 24 hours to prepare.",
)
UNRELATED_DOC = Document("kb-other", "Office locations", "Our offices are in Berlin and Lisbon.")


def _run(query_text: str, documents: list[Document]) -> tuple[Answer, list]:
    index = build_index(documents)
    query = Query("q-1", query_text)
    results = retrieve(index, query)
    return generate_answer(query, results, index.idf), results


def test_answer_cites_only_retrieved_documents():
    answer, results = _run("How do I reset my password?", [PASSWORD_DOC, UNRELATED_DOC])
    retrieved = [result.doc_id for result in results]
    assert not answer.used_fallback
    assert answer.citations == ["kb-pass"]
    assert set(answer.citations) <= set(retrieved)
    assert set(answer.retrieved_doc_ids) == set(retrieved)


def test_answer_is_extractive_from_the_cited_chunk():
    answer, results = _run("How do I reset my password?", [PASSWORD_DOC, UNRELATED_DOC])
    cited_text = " ".join(result.chunk_text for result in results if result.doc_id in answer.citations)
    body = answer.answer.replace("[kb-pass]", "").strip()
    assert body in cited_text


def test_missing_evidence_returns_fallback():
    answer, _ = _run("Do you support Bitcoin payments?", [UNRELATED_DOC])
    assert answer.used_fallback is True
    assert answer.answer == "INSUFFICIENT_EVIDENCE"
    assert answer.citations == []


def test_value_that_varies_is_reported_as_a_limitation():
    answer, _ = _run("How many days is the refund window?", [REFUND_DOC])
    assert not answer.used_fallback
    assert answer.answer.startswith(LIMITATION_PREFIX)
    assert "depends on your plan" in answer.answer
    assert "7 days" not in answer.answer


def test_quantity_question_prefers_the_sentence_with_a_number():
    answer, _ = _run("How long does a data export take to prepare?", [EXPORT_DOC, UNRELATED_DOC])
    assert not answer.used_fallback
    assert "24 hours" in answer.answer


def test_ambiguity_between_equally_strong_documents_falls_back():
    first = Document("kb-a", "Refund policy", "Refunds are processed within 5 business days.")
    second = Document("kb-b", "Refund policy", "Refunds are processed within 10 business days.")
    answer, results = _run("How long do refunds take?", [first, second])
    assert answer.used_fallback is True
    assert answer.citations == []
    assert len(results) == 2


def test_fallback_keeps_retrieval_evidence_for_inspection():
    answer, results = _run("Do you support Bitcoin payments?", [PASSWORD_DOC, UNRELATED_DOC])
    assert answer.retrieved_doc_ids == [result.doc_id for result in results]
    assert answer.retrieved_doc_ids
