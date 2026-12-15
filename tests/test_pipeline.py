import json
from pathlib import Path

import pytest

from rag_pipeline.io_utils import InputError
from rag_pipeline.pipeline import ARTIFACTS, run_pipeline
from validate import validate_run

REPLACEMENT_DOCUMENTS = [
    {
        "doc_id": "kb-02",
        "title": "Payouts",
        "text": "Payouts above 5000 EUR require a compliance check. "
        "The support team cannot push a payout past a compliance check. "
        "Checks usually finish in 2 working days.",
    },
    {
        "doc_id": "kb-01",
        "title": "Regain access",
        "text": "To regain access to your account, complete the account recovery form. "
        "A recovery email arrives within 10 minutes and stays valid for 1 hour.",
    },
    {
        "doc_id": "kb-03",
        "title": "Shipping",
        "text": "Standard shipping takes 4 to 6 working days. Express shipping takes 1 working day.",
    },
]
REPLACEMENT_QUERIES = [
    {"query_id": "ask-d", "question": "Do you accept payment in gold bars?"},
    {"query_id": "ask-c", "question": "How fast is express shipping?"},
    {"query_id": "ask-b", "question": "Is support able to speed up a payout stuck in a compliance check?"},
    {"query_id": "ask-a", "question": "How can I regain account access if I am locked out?"},
]


def _read(root: Path, name: str):
    return json.loads((root / name).read_text(encoding="utf-8"))


def test_replacement_fixtures_run_end_to_end(write_fixtures):
    root = write_fixtures(REPLACEMENT_DOCUMENTS, REPLACEMENT_QUERIES)
    summary = run_pipeline(root / "kb_documents.json", root / "queries.json", root)

    assert summary["queries"] == 4
    for artifact in ARTIFACTS:
        assert (root / artifact).exists(), artifact

    queries = _read(root, "queries.json")
    answers = _read(root, "answers.json")
    responses = _read(root, "final_responses.json")
    retrieval = _read(root, "retrieval_results.json")

    assert [record["query_id"] for record in answers] == [query["query_id"] for query in queries]
    assert [record["query_id"] for record in retrieval] == [query["query_id"] for query in queries]
    assert responses == [
        {
            "query_id": answer["query_id"],
            "answer": answer["answer"],
            "citations": answer["citations"],
            "used_fallback": answer["used_fallback"],
        }
        for answer in answers
    ]

    by_query = {answer["query_id"]: answer for answer in answers}
    assert by_query["ask-d"]["used_fallback"] is True
    assert by_query["ask-a"]["used_fallback"] is False
    assert by_query["ask-a"]["citations"] == ["kb-01"]
    assert by_query["ask-c"]["answer"].startswith("Express shipping takes 1 working day.")

    assert validate_run(root) == []


def test_repeated_runs_produce_identical_artifacts(write_fixtures):
    root = write_fixtures(REPLACEMENT_DOCUMENTS, REPLACEMENT_QUERIES)
    run_pipeline(root / "kb_documents.json", root / "queries.json", root)
    first = {artifact: (root / artifact).read_bytes() for artifact in ARTIFACTS}
    run_pipeline(root / "kb_documents.json", root / "queries.json", root)
    second = {artifact: (root / artifact).read_bytes() for artifact in ARTIFACTS}
    assert first == second


def test_validate_run_detects_tampered_answers(write_fixtures):
    root = write_fixtures(REPLACEMENT_DOCUMENTS, REPLACEMENT_QUERIES)
    run_pipeline(root / "kb_documents.json", root / "queries.json", root)
    answers = _read(root, "answers.json")
    tampered = next(answer for answer in answers if answer["query_id"] == "ask-a")
    tampered["answer"] = "A recovery email arrives within 999 minutes. [kb-01]"
    (root / "answers.json").write_text(json.dumps(answers), encoding="utf-8")
    problems = validate_run(root)
    assert problems
    assert any("unsupported number" in problem or "not traceable" in problem for problem in problems)


@pytest.mark.parametrize(
    "documents, queries, message",
    [
        ([{"doc_id": "a", "title": "t", "text": "body"}], [{"query_id": "q", "question": ""}], "must not be empty"),
        ([{"doc_id": "a", "title": "t", "text": "body"}], [{"query_id": "q"}], "missing required field"),
        (
            [{"doc_id": "a", "title": "t", "text": "one"}, {"doc_id": "a", "title": "t", "text": "two"}],
            [{"query_id": "q", "question": "why"}],
            "duplicate doc_id",
        ),
        ([{"doc_id": "a", "title": "t", "text": ""}], [{"query_id": "q", "question": "why"}], "must not be empty"),
    ],
)
def test_malformed_fixtures_fail_clearly(write_fixtures, documents, queries, message):
    root = write_fixtures(documents, queries)
    with pytest.raises(InputError, match=message):
        run_pipeline(root / "kb_documents.json", root / "queries.json", root)


def test_invalid_json_fails_clearly(write_fixtures):
    root = write_fixtures(REPLACEMENT_DOCUMENTS, REPLACEMENT_QUERIES)
    (root / "queries.json").write_text("{not json", encoding="utf-8")
    with pytest.raises(InputError, match="invalid JSON"):
        run_pipeline(root / "kb_documents.json", root / "queries.json", root)
