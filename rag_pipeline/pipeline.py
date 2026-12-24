"""Stage orchestration: load, index, retrieve, generate, validate, write."""

from __future__ import annotations

from pathlib import Path

from . import generation, validation
from .io_utils import load_documents, load_queries, write_json, write_text
from .models import Answer, Query, RetrievedChunk, ValidationRecord
from .retrieval import EVIDENCE_SCORE_THRESHOLD, MAX_RESULTS, ChunkIndex, build_index, retrieve

RETRIEVAL_ARTIFACT = "retrieval_results.json"
ANSWERS_ARTIFACT = "answers.json"
VALIDATION_ARTIFACT = "validation_report.json"
RESPONSES_ARTIFACT = "final_responses.json"
SUMMARY_ARTIFACT = "run_summary.md"
ARTIFACTS = (
    RETRIEVAL_ARTIFACT,
    ANSWERS_ARTIFACT,
    VALIDATION_ARTIFACT,
    RESPONSES_ARTIFACT,
    SUMMARY_ARTIFACT,
)


def answer_query(index: ChunkIndex, query: Query) -> tuple[Answer, list[RetrievedChunk], list[str]]:
    """Retrieve, answer, and validate one question.

    Returns the final answer, the retrieved chunks, and the issues that made the
    validator reject the first answer. The list is empty when it was accepted.
    """
    results = retrieve(index, query)
    candidate = generation.generate_answer(query, results, index.idf)
    issues = validation.validate_answer(candidate, results)
    final = candidate if not issues else validation.downgrade(candidate, issues)
    return final, results, issues


def run_pipeline(
    kb_path: str | Path = "kb_documents.json",
    queries_path: str | Path = "queries.json",
    out_dir: str | Path = ".",
) -> dict:
    """Run every stage and regenerate all artifacts from the current inputs."""
    out_dir = Path(out_dir)
    documents = load_documents(kb_path)
    queries = load_queries(queries_path)
    index = build_index(documents)

    retrieval_records: list[dict] = []
    answers: list[Answer] = []
    report: list[ValidationRecord] = []

    for query in queries:
        final, results, issues = answer_query(index, query)
        retrieval_records.append(
            {
                "query_id": query.query_id,
                "question": query.question,
                "results": [result.to_artifact() for result in results],
            }
        )
        answers.append(final)
        report.append(
            ValidationRecord(
                query_id=query.query_id,
                passed=not issues,
                issues=issues,
                final_used_fallback=final.used_fallback,
            )
        )

    write_json(out_dir / RETRIEVAL_ARTIFACT, retrieval_records)
    write_json(out_dir / ANSWERS_ARTIFACT, [answer.to_artifact() for answer in answers])
    write_json(out_dir / VALIDATION_ARTIFACT, [record.to_artifact() for record in report])
    write_json(out_dir / RESPONSES_ARTIFACT, [answer.to_response() for answer in answers])
    write_text(out_dir / SUMMARY_ARTIFACT, _summary(documents, queries, retrieval_records, answers, report))

    return {
        "documents": len(documents),
        "queries": len(queries),
        "chunks": len(index.chunks),
        "answered": sum(1 for answer in answers if not answer.used_fallback),
        "fallback": sum(1 for answer in answers if answer.used_fallback),
        "downgraded": sum(1 for record in report if not record.passed),
    }


def _summary(documents, queries, retrieval_records, answers, report) -> str:
    answered = [answer for answer in answers if not answer.used_fallback]
    top_scores = [
        (record["results"][0]["score"] if record["results"] else 0.0, record["query_id"])
        for record in retrieval_records
    ]
    lowest_score, hardest_id = min(top_scores, key=lambda item: (item[0], item[1])) if top_scores else (0.0, "n/a")
    hardest_query = next((query.question for query in queries if query.query_id == hardest_id), "n/a")
    hardest_answer = next((answer for answer in answers if answer.query_id == hardest_id), None)
    hardest_status = "fallback" if hardest_answer is None or hardest_answer.used_fallback else "answered"
    average_top = sum(score for score, _ in top_scores) / len(top_scores) if top_scores else 0.0

    lines = [
        "# Run summary",
        "",
        "## Retrieval method",
        "",
        f"The knowledge base held {len(documents)} documents, split into sentence-aligned chunks "
        f"of at most 60 words. Each query is tokenized (lowercase words, punctuation and stop "
        f"words removed, numbers kept) and every chunk is scored with an additive lexical "
        f"hybrid: IDF-weighted term overlap, a larger bonus for query terms in the title, a "
        f"bonus for the longest run of consecutive query terms, and a small prefix bonus for "
        f"simple morphology such as reset/resets. The top {MAX_RESULTS} chunks are kept, sorted "
        f"by score with doc_id and chunk index as tie-breakers, and a chunk must reach "
        f"{EVIDENCE_SCORE_THRESHOLD:.1f} to support an answer.",
        "",
        "## Tradeoff",
        "",
        "Lexical scoring is fast, dependency-free, and byte-for-byte replayable, but it matches "
        "wording rather than meaning. A paraphrase with no shared vocabulary is missed, which "
        "is why the evidence threshold is conservative and low-scoring questions fall back "
        "instead of producing a fluent guess.",
        "",
        "## Hardest sample query",
        "",
        f"`{hardest_id}` had the weakest top score ({lowest_score:.3f}) and was {hardest_status}: "
        f'"{hardest_query}"',
        "",
        "A weak top score means the question shares little wording with the knowledge base, so "
        "it is where a lexical retriever is least trustworthy.",
        "",
        "## Per-query outcome",
        "",
        "| query_id | top doc | top score | outcome |",
        "| --- | --- | --- | --- |",
    ]
    for record, answer in zip(retrieval_records, answers):
        top = record["results"][0] if record["results"] else None
        lines.append(
            f"| {record['query_id']} | {top['doc_id'] if top else '-'} | "
            f"{top['score'] if top else 0.0:.3f} | "
            f"{'fallback' if answer.used_fallback else 'answered'} |"
        )
    lines += [
        "",
        f"Answered from evidence: {len(answered)} of {len(answers)}. "
        f"Downgraded by the validator: {sum(1 for item in report if not item.passed)}. "
        f"Average top score: {average_top:.3f}.",
        "",
    ]
    return "\n".join(lines)
