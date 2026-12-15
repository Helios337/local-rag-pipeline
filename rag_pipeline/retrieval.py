"""Deterministic lexical hybrid retrieval.

There is no semantic model here. The score is an additive, inspectable sum:

    score = term_overlap      # sum of (1 + log tf) * IDF over distinct query terms
          + title_bonus       # query terms present in the chunk title, weighted higher
          + phrase_bonus      # longest run of consecutive query terms found in the chunk
          + prefix_bonus      # near-miss morphology such as "reset" vs "resets"

IDF is computed over chunks so that rare terms outrank words that appear
everywhere. A zero score means "lexically unrelated"; the generation stage
treats anything below EVIDENCE_SCORE_THRESHOLD as insufficient evidence rather
than as weak support.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from .models import Chunk, Document, Query, RetrievedChunk

MAX_RESULTS = 3
MAX_CHUNK_WORDS = 60
TITLE_WEIGHT = 1.5
PHRASE_WEIGHT = 1.0
PREFIX_WEIGHT = 0.4
EVIDENCE_SCORE_THRESHOLD = 2.0

STOP_WORDS = frozenset(
    """
    a about above after again against all am an and any are as at be because been
    before being below between both but by can could did do does doing down during each
    few for from further had has have having he her here hers herself him himself his
    how i if in into is it its itself just me more most my myself no nor not now of
    off on once only or other our ours ourselves out over own same she should so some
    such than that the their theirs them themselves then there these they this those
    through to too under until up very was we were what when where which while who
    whom why will with would you your yours yourself yourselves
    """.split()
)

_WORD_RE = re.compile(r"[a-z0-9]+")
_SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def tokenize(text: str) -> list[str]:
    """Lowercase word tokens with stop words and single stray letters removed.

    Numbers survive ("30", "2") because support answers depend on them.
    """
    tokens: list[str] = []
    for raw in _WORD_RE.findall(text.lower()):
        if raw in STOP_WORDS:
            continue
        if len(raw) == 1 and not raw.isdigit():
            continue
        tokens.append(raw)
    return tokens


def split_sentences(text: str) -> list[str]:
    parts = (part.strip() for part in _SENTENCE_RE.split(text))
    return [part for part in parts if part]


def _split_long_sentence(sentence: str) -> list[str]:
    words = sentence.split()
    if len(words) <= MAX_CHUNK_WORDS * 2:
        return [sentence]
    return [
        " ".join(words[start : start + MAX_CHUNK_WORDS])
        for start in range(0, len(words), MAX_CHUNK_WORDS)
    ]


def chunk_document(document: Document) -> list[Chunk]:
    """Split a document into sentence-aligned chunks of at most MAX_CHUNK_WORDS words."""
    paragraphs = [part.strip() for part in re.split(r"\n\s*\n", document.text) if part.strip()]
    chunks: list[Chunk] = []
    for paragraph in paragraphs:
        buffer: list[str] = []
        buffer_words = 0
        for sentence in split_sentences(paragraph):
            for piece in _split_long_sentence(sentence):
                piece_words = len(piece.split())
                if buffer and buffer_words + piece_words > MAX_CHUNK_WORDS:
                    chunks.append(Chunk(document.doc_id, document.title, len(chunks), " ".join(buffer)))
                    buffer, buffer_words = [], 0
                buffer.append(piece)
                buffer_words += piece_words
        if buffer:
            chunks.append(Chunk(document.doc_id, document.title, len(chunks), " ".join(buffer)))
    return chunks


@dataclass(frozen=True)
class ChunkIndex:
    chunks: list[Chunk]
    chunk_tokens: list[list[str]]
    title_tokens: list[frozenset[str]]
    idf: dict[str, float]


def build_index(documents: list[Document]) -> ChunkIndex:
    chunks: list[Chunk] = []
    for document in documents:
        chunks.extend(chunk_document(document))
    chunk_tokens = [tokenize(chunk.text) for chunk in chunks]
    title_tokens = [frozenset(tokenize(chunk.title)) for chunk in chunks]
    document_frequency: Counter[str] = Counter()
    for tokens in chunk_tokens:
        document_frequency.update(set(tokens))
    total = len(chunks)
    idf = {term: math.log(1.0 + total / count) for term, count in document_frequency.items()}
    return ChunkIndex(chunks, chunk_tokens, title_tokens, idf)


def longest_phrase_run(query_tokens: list[str], chunk_tokens: list[str]) -> int:
    positions: dict[str, list[int]] = defaultdict(list)
    for position, token in enumerate(chunk_tokens):
        positions[token].append(position)
    best = 0
    for query_position, token in enumerate(query_tokens):
        for chunk_position in positions.get(token, ()):
            length = 1
            while (
                query_position + length < len(query_tokens)
                and chunk_position + length < len(chunk_tokens)
                and query_tokens[query_position + length] == chunk_tokens[chunk_position + length]
            ):
                length += 1
            best = max(best, length)
    return best


def _score(
    query_tokens: list[str],
    chunk_tokens: list[str],
    title_tokens: frozenset[str],
    idf: dict[str, float],
) -> float:
    if not query_tokens:
        return 0.0
    counts = Counter(chunk_tokens)
    distinct_query = list(dict.fromkeys(query_tokens))
    score = 0.0
    matched: set[str] = set()
    for term in distinct_query:
        term_idf = idf.get(term, 0.0)
        frequency = counts.get(term, 0)
        if frequency:
            score += (1.0 + math.log(frequency)) * term_idf
            matched.add(term)
            continue
        if len(term) >= 5:
            near = next(
                (
                    candidate
                    for candidate in counts
                    if len(candidate) >= 5 and (candidate.startswith(term) or term.startswith(candidate))
                ),
                None,
            )
            if near is not None:
                score += PREFIX_WEIGHT * term_idf
                matched.add(term)
    score += TITLE_WEIGHT * sum(idf.get(term, 0.0) for term in matched if term in title_tokens)
    run = longest_phrase_run(query_tokens, chunk_tokens)
    if run >= 2:
        score += PHRASE_WEIGHT * (run - 1)
    return score


def retrieve(index: ChunkIndex, query: Query) -> list[RetrievedChunk]:
    """Return up to MAX_RESULTS chunks ranked by score, then doc_id, then chunk index."""
    query_tokens = tokenize(query.question)
    scored = [
        (
            round(_score(query_tokens, tokens, title, index.idf), 6),
            chunk.doc_id,
            chunk.chunk_index,
            chunk,
        )
        for chunk, tokens, title in zip(index.chunks, index.chunk_tokens, index.title_tokens)
    ]
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))
    results: list[RetrievedChunk] = []
    for rank, (score, doc_id, chunk_index, chunk) in enumerate(scored[:MAX_RESULTS], start=1):
        results.append(
            RetrievedChunk(
                doc_id=doc_id,
                title=chunk.title,
                chunk_text=chunk.text,
                score=score,
                rank=rank,
                chunk_index=chunk_index,
            )
        )
    return results
