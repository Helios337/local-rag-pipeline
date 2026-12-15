"""Deterministic extractive answerer.

Every sentence in a candidate answer is copied verbatim from the top retrieved
chunk, so the answer cannot contain a fact the evidence does not contain. The
stage only decides which sentence to quote, whether the evidence is strong
enough to quote anything, and which document to cite.
"""

from __future__ import annotations

import re

from .models import FALLBACK_ANSWER, LIMITATION_PREFIX, Answer, Query, RetrievedChunk
from .retrieval import EVIDENCE_SCORE_THRESHOLD, longest_phrase_run, split_sentences, tokenize

MIN_SENTENCE_SCORE = 0.8
MIN_ANSWER_COVERAGE = 0.5
AMBIGUITY_RATIO = 0.9
NUMBER_ANSWER_BONUS = 2.5
VARIATION_MARKERS = (
    "depends",
    "depending",
    "varies",
    "vary",
    "by plan",
    "by region",
    "by jurisdiction",
    "some plans",
    "some users",
    "different plans",
)
VALUE_SEEKING_PHRASES = (
    "how many",
    "how much",
    "how long",
    "how often",
    "how soon",
    "what is the",
    "what's the",
    "what percentage",
    "which",
)
QUANTITY_PHRASES = (
    "how many",
    "how much",
    "how long",
    "how soon",
    "how often",
    "what percentage",
    "minimum",
    "maximum",
    "price",
    "cost",
)

_NUMBER_RE = re.compile(r"\d+(?:[.,]\d+)?")


def _numbers(text: str) -> set[str]:
    return set(_NUMBER_RE.findall(text))


def _fallback(query: Query, results: list[RetrievedChunk]) -> Answer:
    return Answer(
        query_id=query.query_id,
        question=query.question,
        retrieved_doc_ids=[result.doc_id for result in results],
        answer=FALLBACK_ANSWER,
        citations=[],
        used_fallback=True,
    )


def _matches(term: str, present: set[str]) -> bool:
    """Exact token match, plus a prefix match for words of five or more letters."""
    if term in present:
        return True
    if len(term) < 5:
        return False
    return any(len(candidate) >= 5 and (candidate.startswith(term) or term.startswith(candidate)) for candidate in present)


def _sentence_score(
    query_tokens: list[str],
    sentence_tokens: list[str],
    idf: dict[str, float],
    quantity_question: bool,
) -> float:
    present = set(sentence_tokens)
    score = sum(idf.get(term, 0.0) for term in dict.fromkeys(query_tokens) if _matches(term, present))
    run = longest_phrase_run(query_tokens, sentence_tokens)
    if run >= 2:
        score += run - 1
    if quantity_question and _numbers(" ".join(sentence_tokens)):
        score += NUMBER_ANSWER_BONUS
    return score


def _best_sentence(
    query_tokens: list[str], result: RetrievedChunk, idf: dict[str, float], quantity_question: bool
) -> tuple[float, str]:
    best_score = 0.0
    best_text = ""
    for sentence in split_sentences(result.chunk_text):
        score = _sentence_score(query_tokens, tokenize(sentence), idf, quantity_question)
        if score > best_score:
            best_score, best_text = score, sentence
    return best_score, best_text


def _coverage(query_tokens: list[str], sentence: str) -> float:
    distinct = list(dict.fromkeys(query_tokens))
    if not distinct:
        return 1.0
    present = set(tokenize(sentence))
    return sum(1 for term in distinct if _matches(term, present)) / len(distinct)


def _best_variation_sentence(
    query_tokens: list[str], result: RetrievedChunk, idf: dict[str, float], best_score: float
) -> str | None:
    """A sentence that says the value depends on something, when the question asks for one value."""
    best: tuple[float, str] = (0.0, "")
    for sentence in split_sentences(result.chunk_text):
        lowered = sentence.lower()
        if not any(marker in lowered for marker in VARIATION_MARKERS):
            continue
        score = _sentence_score(query_tokens, tokenize(sentence), idf, False)
        if score > best[0]:
            best = (score, sentence)
    score, sentence = best
    if not sentence or score < MIN_SENTENCE_SCORE or score < 0.5 * best_score:
        return None
    if _coverage(query_tokens, sentence) < MIN_ANSWER_COVERAGE:
        return None
    return sentence


def generate_answer(query: Query, results: list[RetrievedChunk], idf: dict[str, float]) -> Answer:
    """Quote the best supporting sentence from the top chunk, or return the fallback."""
    eligible = [result for result in results if result.score >= EVIDENCE_SCORE_THRESHOLD]
    if not eligible:
        return _fallback(query, results)
    if (
        len(eligible) > 1
        and eligible[1].doc_id != eligible[0].doc_id
        and eligible[1].score >= AMBIGUITY_RATIO * eligible[0].score
    ):
        # Two documents are equally strong candidates, so the evidence is ambiguous.
        return _fallback(query, results)

    question = query.question.lower()
    query_tokens = tokenize(query.question)
    quantity_question = any(phrase in question for phrase in QUANTITY_PHRASES)
    best_score, sentence = _best_sentence(query_tokens, eligible[0], idf, quantity_question)

    doc_id = eligible[0].doc_id
    value_seeking = any(phrase in question for phrase in VALUE_SEEKING_PHRASES)
    if value_seeking:
        variation = _best_variation_sentence(query_tokens, eligible[0], idf, best_score)
        if variation is not None:
            return Answer(
                query_id=query.query_id,
                question=query.question,
                retrieved_doc_ids=[result.doc_id for result in results],
                answer=f"{LIMITATION_PREFIX}{variation} [{doc_id}]",
                citations=[doc_id],
                used_fallback=False,
            )

    if not sentence or best_score < MIN_SENTENCE_SCORE:
        return _fallback(query, results)
    if _coverage(query_tokens, sentence) < MIN_ANSWER_COVERAGE:
        return _fallback(query, results)

    return Answer(
        query_id=query.query_id,
        question=query.question,
        retrieved_doc_ids=[result.doc_id for result in results],
        answer=f"{sentence} [{doc_id}]",
        citations=[doc_id],
        used_fallback=False,
    )
