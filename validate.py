"""Artifact and cross-reference checks for a completed run.

Run after `python main.py`. Exits non-zero when any artifact is missing, stale,
malformed, or inconsistent with another artifact.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rag_pipeline.io_utils import InputError, load_documents, load_queries
from rag_pipeline.models import Answer, RetrievedChunk
from rag_pipeline.pipeline import (
    ANSWERS_ARTIFACT,
    RESPONSES_ARTIFACT,
    RETRIEVAL_ARTIFACT,
    SUMMARY_ARTIFACT,
    VALIDATION_ARTIFACT,
)
from rag_pipeline.retrieval import MAX_RESULTS
from rag_pipeline.validation import validate_answer

RESULT_KEYS = {"doc_id", "title", "chunk_text", "score", "rank", "chunk_index"}
ANSWER_KEYS = {"query_id", "question", "retrieved_doc_ids", "answer", "citations", "used_fallback"}
REPORT_KEYS = {"query_id", "passed", "issues", "final_used_fallback"}
RESPONSE_KEYS = {"query_id", "answer", "citations", "used_fallback"}


def _load(root: Path, name: str, problems: list[str]):
    path = root / name
    if not path.exists():
        problems.append(f"{name}: missing")
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        problems.append(f"{name}: invalid JSON ({exc.msg} at line {exc.lineno})")
        return None


def validate_run(root: str | Path = ".") -> list[str]:
    root = Path(root)
    problems: list[str] = []
    documents = load_documents(root / "kb_documents.json")
    queries = load_queries(root / "queries.json")
    known_documents = {document.doc_id for document in documents}
    query_ids = [query.query_id for query in queries]
    question_by_id = {query.query_id: query.question for query in queries}

    if not (root / SUMMARY_ARTIFACT).exists():
        problems.append(f"{SUMMARY_ARTIFACT}: missing")
    retrieval = _load(root, RETRIEVAL_ARTIFACT, problems)
    answers = _load(root, ANSWERS_ARTIFACT, problems)
    report = _load(root, VALIDATION_ARTIFACT, problems)
    responses = _load(root, RESPONSES_ARTIFACT, problems)
    if None in (retrieval, answers, report, responses):
        return problems
    for name, payload in (
        (RETRIEVAL_ARTIFACT, retrieval),
        (ANSWERS_ARTIFACT, answers),
        (VALIDATION_ARTIFACT, report),
        (RESPONSES_ARTIFACT, responses),
    ):
        if not isinstance(payload, list):
            problems.append(f"{name}: expected a JSON array")
            return problems

    retrieval_by_query: dict[str, dict] = {}
    for record in retrieval:
        if not isinstance(record, dict) or "query_id" not in record:
            problems.append(f"{RETRIEVAL_ARTIFACT}: record without query_id")
            continue
        if record["query_id"] in retrieval_by_query:
            problems.append(f"{RETRIEVAL_ARTIFACT}: duplicate query_id {record['query_id']}")
        retrieval_by_query[record["query_id"]] = record
        results = record.get("results", [])
        if not isinstance(results, list):
            problems.append(f"{RETRIEVAL_ARTIFACT}[{record['query_id']}]: results must be a list")
            continue
        if len(results) > MAX_RESULTS:
            problems.append(f"{RETRIEVAL_ARTIFACT}[{record['query_id']}]: more than {MAX_RESULTS} results")
        scores = [result.get("score", 0) for result in results]
        if scores != sorted(scores, reverse=True):
            problems.append(f"{RETRIEVAL_ARTIFACT}[{record['query_id']}]: results not sorted by score")
        if [result.get("rank") for result in results] != list(range(1, len(results) + 1)):
            problems.append(f"{RETRIEVAL_ARTIFACT}[{record['query_id']}]: ranks are not sequential")
        for result in results:
            if set(result) != RESULT_KEYS:
                problems.append(
                    f"{RETRIEVAL_ARTIFACT}[{record['query_id']}]: result keys {sorted(result)} "
                    f"do not match {sorted(RESULT_KEYS)}"
                )
            if result.get("doc_id") not in known_documents:
                problems.append(
                    f"{RETRIEVAL_ARTIFACT}[{record['query_id']}]: unknown doc_id {result.get('doc_id')!r}"
                )
            if not str(result.get("chunk_text", "")).strip():
                problems.append(f"{RETRIEVAL_ARTIFACT}[{record['query_id']}]: empty chunk_text")

    if sorted(retrieval_by_query) != sorted(query_ids):
        problems.append(f"{RETRIEVAL_ARTIFACT}: query ids do not match {root / 'queries.json'}")

    checked_answers: list[Answer] = []
    for record in answers:
        if not isinstance(record, dict) or set(record) != ANSWER_KEYS:
            problems.append(f"{ANSWERS_ARTIFACT}: record keys do not match {sorted(ANSWER_KEYS)}")
            continue
        query_id = record["query_id"]
        if question_by_id.get(query_id) != record["question"]:
            problems.append(f"{ANSWERS_ARTIFACT}[{query_id}]: question does not match queries.json")
        retrieval_record = retrieval_by_query.get(query_id)
        if retrieval_record is None:
            problems.append(f"{ANSWERS_ARTIFACT}[{query_id}]: no retrieval record")
            continue
        retrieved_ids = [result["doc_id"] for result in retrieval_record["results"]]
        if record["retrieved_doc_ids"] != retrieved_ids:
            problems.append(f"{ANSWERS_ARTIFACT}[{query_id}]: retrieved_doc_ids do not match retrieval")
        results = [
            RetrievedChunk(
                doc_id=result["doc_id"],
                title=result["title"],
                chunk_text=result["chunk_text"],
                score=result["score"],
                rank=result["rank"],
                chunk_index=result["chunk_index"],
            )
            for result in retrieval_record["results"]
        ]
        answer = Answer(
            query_id=query_id,
            question=record["question"],
            retrieved_doc_ids=list(record["retrieved_doc_ids"]),
            answer=record["answer"],
            citations=list(record["citations"]),
            used_fallback=bool(record["used_fallback"]),
        )
        for issue in validate_answer(answer, results):
            problems.append(f"{ANSWERS_ARTIFACT}[{query_id}]: {issue}")
        checked_answers.append(answer)

    report_by_query: dict[str, dict] = {}
    for record in report:
        if not isinstance(record, dict) or set(record) != REPORT_KEYS:
            problems.append(f"{VALIDATION_ARTIFACT}: record keys do not match {sorted(REPORT_KEYS)}")
            continue
        report_by_query[record["query_id"]] = record
        if not isinstance(record["issues"], list) or not isinstance(record["passed"], bool):
            problems.append(f"{VALIDATION_ARTIFACT}[{record['query_id']}]: wrong field types")
        if not record["passed"] and record["final_used_fallback"] is not True:
            problems.append(f"{VALIDATION_ARTIFACT}[{record['query_id']}]: failed answer was not downgraded")
    if sorted(report_by_query) != sorted(query_ids):
        problems.append(f"{VALIDATION_ARTIFACT}: query ids do not match {root / 'queries.json'}")

    answer_by_query = {answer.query_id: answer for answer in checked_answers}
    for query_id, record in report_by_query.items():
        answer = answer_by_query.get(query_id)
        if answer is None:
            continue
        if record["final_used_fallback"] != answer.used_fallback:
            problems.append(f"{VALIDATION_ARTIFACT}[{query_id}]: final_used_fallback disagrees with answers")
        if answer.used_fallback and not record["passed"] and not record["issues"]:
            problems.append(f"{VALIDATION_ARTIFACT}[{query_id}]: downgraded without a recorded reason")
        if record["passed"] and record["issues"]:
            problems.append(f"{VALIDATION_ARTIFACT}[{query_id}]: passed with issues recorded")

    if sorted(answer_by_query) != sorted(query_ids):
        problems.append(f"{ANSWERS_ARTIFACT}: query ids do not match {root / 'queries.json'}")

    expected_responses = [answer.to_response() for answer in checked_answers]
    if responses != expected_responses:
        problems.append(f"{RESPONSES_ARTIFACT}: does not match validated answers.json")
    for record in responses:
        if not isinstance(record, dict) or set(record) != RESPONSE_KEYS:
            problems.append(f"{RESPONSES_ARTIFACT}: record keys do not match {sorted(RESPONSE_KEYS)}")
            break

    return problems


def main(argv: list[str] | None = None) -> int:
    root = Path(argv[0]) if argv else Path(".")
    try:
        problems = validate_run(root)
    except InputError as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2
    if problems:
        for problem in problems:
            print(f"FAIL {problem}")
        return 1
    print(f"OK {root.resolve()}: artifacts are consistent and every answer passes validation")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
