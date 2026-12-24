import json

import pytest

import main
from rag_pipeline.models import FALLBACK_ANSWER


@pytest.fixture
def ask(project_root, tmp_path, monkeypatch, capsys):
    """Run the command from an empty folder and return its exit code and output."""

    def run(question: str) -> tuple[int, str]:
        monkeypatch.chdir(tmp_path)
        code = main.main(["--kb", str(project_root / "kb_documents.json"), "--ask", question])
        assert list(tmp_path.iterdir()) == [], "asking a question must not write files"
        captured = capsys.readouterr()
        return code, captured.out + captured.err

    return run


def test_every_sample_question_gets_the_same_answer_as_a_full_run(project_root, ask):
    responses = json.loads((project_root / "final_responses.json").read_text(encoding="utf-8"))
    questions = json.loads((project_root / "queries.json").read_text(encoding="utf-8"))
    for query, response in zip(questions, responses, strict=True):
        code, output = ask(query["question"])
        assert code == 0
        assert output.startswith(response["answer"])
        assert ("Source: " in output) == (not response["used_fallback"])


def test_an_answer_names_its_source(ask):
    _, output = ask("How can I reset my password?")
    assert output.endswith("Source: Password reset [D1]\n")


def test_an_unknown_topic_is_admitted_without_naming_unrelated_documents(ask):
    code, output = ask("Zebra quantum trombone?")
    assert code == 0
    assert output.startswith(FALLBACK_ANSWER)
    assert "Closest documents" not in output


def test_an_empty_question_is_an_input_error(ask):
    code, output = ask("   ")
    assert code == 2
    assert "must not be empty" in output
