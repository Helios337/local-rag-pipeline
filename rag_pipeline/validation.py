"""Citation, evidence, and unsupported-claim gate.

The validator is a safety net, not a proof of correctness: it can show that an
answer is grounded in the cited retrieved text, but it cannot show that the
retrieved text actually answers the question.
"""

from __future__ import annotations

import re

from .models import FALLBACK_ANSWER, LIMITATION_PREFIX, Answer, RetrievedChunk
from .retrieval import tokenize

SUPPORT_COVERAGE_THRESHOLD = 0.7
POLICY_TERMS = frozenset(
    """
    must may cannot can't required require requires allowed permit permitted
    prohibited forbidden eligible ineligible entitled guarantee guaranteed never
    always
    """.split()
)
MONTHS = frozenset(
    "january february march april may june july august september october november december".split()
)
_DATE_RE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b")
_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")


def _evidence_tokens(citations: list[str], results: list[RetrievedChunk]) -> set[str]:
    cited = {result.doc_id for result in results if result.doc_id in citations}
    tokens: set[str] = set()
    for result in results:
        if result.doc_id in cited:
            tokens.update(tokenize(result.chunk_text))
    return tokens


def _answer_body(answer: str) -> str:
    body = re.sub(r"\[[^\]]+\]+", " ", answer).strip()
    if body.startswith(LIMITATION_PREFIX):
        body = body[len(LIMITATION_PREFIX) :]
    return body


def validate_answer(answer: Answer, results: list[RetrievedChunk]) -> list[str]:
    """Return the list of issues; an empty list means the answer passes."""
    issues: list[str] = []
    retrieved_ids = {result.doc_id for result in results}

    if answer.used_fallback:
        if answer.answer.strip() != FALLBACK_ANSWER:
            issues.append("fallback answer must be exactly INSUFFICIENT_EVIDENCE")
        if answer.citations:
            issues.append("fallback answer must not cite documents")
        return issues

    if answer.answer.strip() == FALLBACK_ANSWER:
        issues.append("non-fallback answer must not be the fallback text")
    if not answer.citations:
        issues.append("answer has no citations")

    unknown = [doc_id for doc_id in answer.citations if doc_id not in retrieved_ids]
    if unknown:
        issues.append(f"citations not present in retrieval results: {', '.join(sorted(unknown))}")

    if issues:
        return issues

    evidence = _evidence_tokens(answer.citations, results)
    body = _answer_body(answer.answer)
    if not evidence:
        issues.append("cited documents have no retrieved text to support the answer")
        return issues

    answer_tokens = set(tokenize(body))
    if answer_tokens:
        covered = len(answer_tokens & evidence) / len(answer_tokens)
        if covered < SUPPORT_COVERAGE_THRESHOLD:
            issues.append(
                f"answer wording is not traceable to cited evidence "
                f"(coverage {covered:.2f} < {SUPPORT_COVERAGE_THRESHOLD:.2f})"
            )

    for number in _NUMBER_RE.findall(body):
        if number not in evidence:
            issues.append(f"unsupported number in answer: {number}")
    for date in _DATE_RE.findall(body):
        if date not in _evidence_text(results, answer.citations):
            issues.append(f"unsupported date in answer: {date}")
    answer_words = set(re.findall(r"[a-z']+", body.lower()))
    for month in MONTHS & answer_words:
        if month not in evidence:
            issues.append(f"unsupported date reference in answer: {month}")
    for term in POLICY_TERMS & answer_words:
        if term not in evidence:
            issues.append(f"unsupported policy term in answer: {term}")
    return issues


def _evidence_text(results: list[RetrievedChunk], citations: list[str]) -> str:
    cited = set(citations)
    return " ".join(result.chunk_text for result in results if result.doc_id in cited).lower()


def downgrade(answer: Answer, issues: list[str]) -> Answer:
    """Replace a failed answer with the explicit fallback."""
    return Answer(
        query_id=answer.query_id,
        question=answer.question,
        retrieved_doc_ids=list(answer.retrieved_doc_ids),
        answer=FALLBACK_ANSWER,
        citations=[],
        used_fallback=True,
    )
