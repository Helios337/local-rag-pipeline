"""Replayable CLI entry point for the local RAG pipeline."""

from __future__ import annotations

import argparse
import sys

from rag_pipeline.io_utils import InputError, load_documents
from rag_pipeline.models import Query
from rag_pipeline.pipeline import answer_query, run_pipeline
from rag_pipeline.retrieval import build_index


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replayable local RAG pipeline for support questions.")
    parser.add_argument("--kb", default="kb_documents.json", help="knowledge base JSON file")
    parser.add_argument("--queries", default="queries.json", help="queries JSON file")
    parser.add_argument("--out", default=".", help="directory for generated artifacts")
    parser.add_argument(
        "--ask", metavar="QUESTION", help="answer one question on the screen, without writing any file"
    )
    return parser


def ask(kb_path: str, question: str) -> str:
    """Answer one question with the same retrieval, evidence rules, and validator as a full run."""
    if not question.strip():
        raise InputError("--ask: the question must not be empty")
    index = build_index(load_documents(kb_path))
    answer, results, _ = answer_query(index, Query("ask", question.strip()))
    titles = {result.doc_id: result.title for result in results}
    if not answer.used_fallback:
        sources = ", ".join(f"{titles[doc_id]} [{doc_id}]" for doc_id in answer.citations)
        return f"{answer.answer}\nSource: {sources}"
    closest = dict.fromkeys(f"{result.title} [{result.doc_id}]" for result in results if result.score > 0)
    looked_at = f"\nClosest documents: {', '.join(closest)}" if closest else ""
    return f"{answer.answer}: the knowledge base does not clearly answer this question.{looked_at}"


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if args.ask is not None:
            print(ask(args.kb, args.ask))
            return 0
        summary = run_pipeline(args.kb, args.queries, args.out)
    except InputError as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2
    print(
        f"{summary['documents']} documents, {summary['chunks']} chunks, "
        f"{summary['queries']} queries: {summary['answered']} answered, "
        f"{summary['fallback']} fallback ({summary['downgraded']} downgraded by validation)"
    )
    print(f"artifacts written to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
