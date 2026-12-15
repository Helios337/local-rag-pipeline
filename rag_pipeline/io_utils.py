"""Strict JSON loading and atomic artifact writes."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

from .models import Document, Query


class InputError(ValueError):
    """Raised when an input fixture does not match the documented schema."""


def _load_array(path: Path) -> list[Any]:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError as exc:
        raise InputError(f"{path}: file not found") from exc
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise InputError(f"{path}: invalid JSON ({exc.msg} at line {exc.lineno})") from exc
    if not isinstance(payload, list):
        raise InputError(f"{path}: expected a JSON array, got {type(payload).__name__}")
    if not payload:
        raise InputError(f"{path}: expected at least one record")
    return payload


def _required_str(record: Any, key: str, where: str) -> str:
    if not isinstance(record, dict):
        raise InputError(f"{where}: expected an object, got {type(record).__name__}")
    if key not in record:
        raise InputError(f"{where}: missing required field '{key}'")
    value = record[key]
    if not isinstance(value, str):
        raise InputError(f"{where}: field '{key}' must be a string")
    if not value.strip():
        raise InputError(f"{where}: field '{key}' must not be empty")
    return value.strip()


def load_documents(path: str | Path) -> list[Document]:
    path = Path(path)
    documents: list[Document] = []
    seen: set[str] = set()
    for position, record in enumerate(_load_array(path)):
        where = f"{path}[{position}]"
        doc = Document(
            doc_id=_required_str(record, "doc_id", where),
            title=_required_str(record, "title", where),
            text=_required_str(record, "text", where),
        )
        if doc.doc_id in seen:
            raise InputError(f"{where}: duplicate doc_id '{doc.doc_id}'")
        seen.add(doc.doc_id)
        documents.append(doc)
    return documents


def load_queries(path: str | Path) -> list[Query]:
    path = Path(path)
    queries: list[Query] = []
    seen: set[str] = set()
    for position, record in enumerate(_load_array(path)):
        where = f"{path}[{position}]"
        query = Query(
            query_id=_required_str(record, "query_id", where),
            question=_required_str(record, "question", where),
        )
        if query.query_id in seen:
            raise InputError(f"{where}: duplicate query_id '{query.query_id}'")
        seen.add(query.query_id)
        queries.append(query)
    return queries


def _atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temp_name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(text)
        os.chmod(temp_name, 0o644)
        os.replace(temp_name, path)
    except BaseException:
        os.unlink(temp_name)
        raise


def write_json(path: str | Path, payload: Any) -> None:
    """Write stable, human-readable JSON, replacing the target atomically."""
    path = Path(path)
    _atomic_write(path, json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n")


def write_text(path: str | Path, text: str) -> None:
    _atomic_write(Path(path), text)
