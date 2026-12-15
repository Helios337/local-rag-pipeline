"""Typed records shared by every pipeline stage."""

from __future__ import annotations

from dataclasses import dataclass, field

FALLBACK_ANSWER = "INSUFFICIENT_EVIDENCE"
LIMITATION_PREFIX = "The evidence does not give one universal value: "


@dataclass(frozen=True)
class Document:
    doc_id: str
    title: str
    text: str


@dataclass(frozen=True)
class Query:
    query_id: str
    question: str


@dataclass(frozen=True)
class Chunk:
    doc_id: str
    title: str
    chunk_index: int
    text: str


@dataclass(frozen=True)
class RetrievedChunk:
    doc_id: str
    title: str
    chunk_text: str
    score: float
    rank: int
    chunk_index: int

    def to_artifact(self) -> dict:
        return {
            "doc_id": self.doc_id,
            "title": self.title,
            "chunk_text": self.chunk_text,
            "score": self.score,
            "rank": self.rank,
            "chunk_index": self.chunk_index,
        }


@dataclass(frozen=True)
class Answer:
    query_id: str
    question: str
    retrieved_doc_ids: list[str]
    answer: str
    citations: list[str]
    used_fallback: bool

    def to_artifact(self) -> dict:
        return {
            "query_id": self.query_id,
            "question": self.question,
            "retrieved_doc_ids": list(self.retrieved_doc_ids),
            "answer": self.answer,
            "citations": list(self.citations),
            "used_fallback": self.used_fallback,
        }

    def to_response(self) -> dict:
        return {
            "query_id": self.query_id,
            "answer": self.answer,
            "citations": list(self.citations),
            "used_fallback": self.used_fallback,
        }


@dataclass
class ValidationRecord:
    query_id: str
    passed: bool
    issues: list[str] = field(default_factory=list)
    final_used_fallback: bool = False

    def to_artifact(self) -> dict:
        return {
            "query_id": self.query_id,
            "passed": self.passed,
            "issues": list(self.issues),
            "final_used_fallback": self.final_used_fallback,
        }
