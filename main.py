"""Replayable CLI entry point for the local RAG pipeline."""

from __future__ import annotations

import argparse
import sys

from rag_pipeline.io_utils import InputError
from rag_pipeline.pipeline import run_pipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Replayable local RAG pipeline for support questions.")
    parser.add_argument("--kb", default="kb_documents.json", help="knowledge base JSON file")
    parser.add_argument("--queries", default="queries.json", help="queries JSON file")
    parser.add_argument("--out", default=".", help="directory for generated artifacts")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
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
