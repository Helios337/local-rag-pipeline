from rag_pipeline.io_utils import load_documents, load_queries
from rag_pipeline.models import Document, Query
from rag_pipeline.retrieval import (
    MAX_CHUNK_WORDS,
    MAX_RESULTS,
    build_index,
    chunk_document,
    retrieve,
    tokenize,
)


def test_tokenize_removes_punctuation_and_stop_words():
    assert tokenize("The reset link expires in 24 hours!") == ["reset", "link", "expires", "24", "hours"]


def test_tokenize_keeps_meaningful_numbers():
    assert "30" in tokenize("Refunds within 30 days.")
    assert "6" in tokenize("Wait 6 hours, not 12.")


def test_tokenize_drops_single_letters():
    assert tokenize("a b c ok") == ["ok"]


def test_chunking_preserves_identity_and_handles_short_document():
    document = Document("kb-9", "Short title", "One sentence only.")
    chunks = chunk_document(document)
    assert len(chunks) == 1
    assert chunks[0].doc_id == "kb-9"
    assert chunks[0].title == "Short title"
    assert chunks[0].chunk_index == 0
    assert chunks[0].text == "One sentence only."


def test_chunking_splits_long_documents_within_word_budget():
    paragraph = " ".join(f"Sentence {number} explains the policy in detail." for number in range(40))
    chunks = chunk_document(Document("long", "Long", paragraph))
    assert len(chunks) > 1
    assert all(len(chunk.text.split()) <= MAX_CHUNK_WORDS for chunk in chunks)
    assert [chunk.chunk_index for chunk in chunks] == list(range(len(chunks)))
    assert all(chunk.doc_id == "long" for chunk in chunks)


def test_chunking_splits_a_single_overlong_sentence():
    chunks = chunk_document(Document("one", "One", " ".join(["word"] * 200)))
    assert len(chunks) > 1
    assert all(len(chunk.text.split()) <= MAX_CHUNK_WORDS for chunk in chunks)


def test_retrieval_returns_the_relevant_document(project_root):
    index = build_index(load_documents(project_root / "kb_documents.json"))
    queries = {query.query_id: query for query in load_queries(project_root / "queries.json")}
    expected = {
        "Q1": "D1",
        "Q2": "D2",
        "Q3": "D4",
        "Q4": "D3",
        "Q5": "D5",
    }
    for query_id, doc_id in expected.items():
        assert retrieve(index, queries[query_id])[0].doc_id == doc_id


def test_retrieval_is_deterministic(project_root):
    documents = load_documents(project_root / "kb_documents.json")
    query = load_queries(project_root / "queries.json")[0]
    first = [result.to_artifact() for result in retrieve(build_index(documents), query)]
    second = [result.to_artifact() for result in retrieve(build_index(documents), query)]
    assert first == second


def test_retrieval_does_not_depend_on_document_order(project_root):
    documents = load_documents(project_root / "kb_documents.json")
    queries = load_queries(project_root / "queries.json")
    forward = build_index(documents)
    backward = build_index(list(reversed(documents)))
    for query in queries:
        assert [result.doc_id for result in retrieve(forward, query)] == [
            result.doc_id for result in retrieve(backward, query)
        ]


def test_retrieval_returns_at_most_three_results(project_root):
    index = build_index(load_documents(project_root / "kb_documents.json"))
    for query in load_queries(project_root / "queries.json"):
        results = retrieve(index, query)
        assert len(results) <= MAX_RESULTS
        assert [result.rank for result in results] == list(range(1, len(results) + 1))
        assert [result.score for result in results] == sorted(
            [result.score for result in results], reverse=True
        )


def test_unrelated_query_scores_zero_but_stays_visible(project_root):
    index = build_index(load_documents(project_root / "kb_documents.json"))
    results = retrieve(index, Query("QX", "Do you offer a student discount?"))
    assert results
    assert all(result.score == 0.0 for result in results)
