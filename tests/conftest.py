import json
from pathlib import Path

import pytest


@pytest.fixture
def project_root() -> Path:
    return Path(__file__).resolve().parents[1]


@pytest.fixture
def write_fixtures(tmp_path: Path):
    def build(documents: list[dict], queries: list[dict]) -> Path:
        (tmp_path / "kb_documents.json").write_text(json.dumps(documents), encoding="utf-8")
        (tmp_path / "queries.json").write_text(json.dumps(queries), encoding="utf-8")
        return tmp_path

    return build
