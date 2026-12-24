# Replayable local RAG pipeline

A command-line retrieval-augmented generation pipeline for support questions.
It reads `kb_documents.json` and `queries.json` from the repository root, retrieves the three most relevant local chunks per question, writes an answer that quotes the retrieved evidence with document citations, and falls back to `INSUFFICIENT_EVIDENCE` when the evidence is weak, missing, or ambiguous.
Everything runs offline with the Python standard library, and every stage writes an inspectable artifact.

Design decisions, contracts, and tradeoffs are documented in [DESIGN.md](DESIGN.md).

## Requirements

- Python 3.11 or newer.
- `pytest` for the test suite only.
- No network access, API key, model download, or vector database.

## How it works

```mermaid
flowchart TD
    docs["kb_documents.json"] --> chunks["Chunks of at most 60 words"]
    chunks --> search["Lexical search<br/>terms, title, phrase, prefix"]
    q["queries.json"] --> search
    search --> answer["Copy one sentence<br/>from the best chunk"]
    answer --> check{"Validator:<br/>is it grounded?"}
    check -->|yes| final["final_responses.json"]
    check -->|no| fallback["INSUFFICIENT_EVIDENCE"]
    fallback --> final
```

## Setup and commands

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
python main.py
python validate.py
python -m pytest -q
```

`python main.py` regenerates every artifact from the current input files in the current directory.
`python validate.py` checks the artifacts against each other and re-runs the answer validator on the final output.
Both commands exit non-zero on failure.

Optional flags:

```bash
python main.py --kb path/to/docs.json --queries path/to/queries.json --out path/to/run
python validate.py path/to/run
```

`validate.py` also reads `kb_documents.json` and `queries.json`, so it expects them in the run directory it is given.

## Ask one question

```bash
python main.py --ask "How can I reset my password?"
```

```text
To reset your password, open the sign-in page and choose Forgot password. [D1]
Source: Password reset [D1]
```

It uses the same search, evidence rules, and validator as a full run, but prints the answer and writes no files.
Add `--kb path/to/docs.json` to ask your own documents.
When the documents do not clearly answer the question, it says so and names the closest ones.

## Inputs

`kb_documents.json` is an array of documents:

```json
[{ "doc_id": "D1", "title": "Password reset", "text": "..." }]
```

`queries.json` is an array of questions:

```json
[{ "query_id": "Q1", "question": "How can I reset my password?" }]
```

The loader fails loudly for malformed JSON, a non-array payload, an empty array, a missing or non-string field, an empty field value, or duplicate `doc_id` / `query_id` values.
Nothing is silently repaired, because the pipeline must not hide broken evaluator fixtures.

The evaluator may replace both files with fixtures that use different IDs, ordering, and wording.
No code path branches on a sample ID or sample text.

## Artifacts

| File | Contents |
| --- | --- |
| `retrieval_results.json` | One record per query: `query_id`, `question`, and up to three results with `doc_id`, `title`, `chunk_text`, `score`, `rank`, `chunk_index`. |
| `answers.json` | Post-validation answers: `query_id`, `question`, `retrieved_doc_ids`, `answer`, `citations`, `used_fallback`. |
| `validation_report.json` | One record per query: `query_id`, `passed`, `issues`, `final_used_fallback`. Failed candidates keep their issues here even though the final answer is downgraded. |
| `final_responses.json` | Downstream-ready subset: `query_id`, `answer`, `citations`, `used_fallback`. It never contains an unvalidated answer. |
| `run_summary.md` | Retrieval method, one tradeoff, the hardest sample query, and a per-query outcome table. |

JSON is written with sorted keys and two-space indentation so repeated runs are byte-identical.
Writes replace the target atomically, so a crash cannot leave a half-written artifact.

## Retrieval

Documents are split into sentence-aligned chunks of at most 60 words, and every chunk keeps its `doc_id` and title.
Text is lowercased and tokenized into words, punctuation and stop words are dropped, and numbers are kept because support answers often hinge on them.

Each chunk gets an additive lexical hybrid score:

```text
score = term_overlap     # (1 + log tf) * IDF per distinct query term
      + title_bonus      # query terms found in the chunk title, weighted higher
      + phrase_bonus     # longest run of consecutive query terms in the chunk
      + prefix_bonus     # near-miss morphology, e.g. reset vs resets
```

IDF is computed over chunks.
Results are sorted by descending score with `doc_id` and then chunk index as tie-breakers, and at most three are returned.
A zero-score chunk stays visible in `retrieval_results.json` so a reviewer can see what was retrieved, but only chunks at or above `EVIDENCE_SCORE_THRESHOLD` (2.0) can support an answer.

## Answers and validation

Answer generation is extractive: it selects one sentence from the top chunk and copies it verbatim, so no date, number, permission, or procedure can appear that the evidence does not contain.
The selected sentence must clear a minimum lexical score and cover at least half of the question's content tokens, otherwise the answer is the fallback.
If the question asks for a single value and the evidence says the value depends on a plan, region, or segment, the answer states that limitation instead of quoting one branch of the policy.
If the two strongest chunks come from different documents with scores within 10 percent of each other, the evidence is treated as ambiguous and the answer falls back.

Before an answer is written, the validator requires:

1. A non-fallback answer has at least one citation.
2. Every citation is in that query's `retrieved_doc_ids` and has retrieved text.
3. A fallback answer is exactly `INSUFFICIENT_EVIDENCE` with no citations.
4. The answer wording is traceable to the cited chunks (token coverage of at least 0.7, ignoring the citation markers).
5. No number, ISO date, month name, or policy term in the answer is absent from the cited evidence.

A failing answer is replaced with the fallback and the original issues stay in `validation_report.json`.
The validator is a safety gate, not a semantic judge: it can show that an answer is grounded in the cited text, but it cannot prove that the retrieved text actually answers the question.

## Design tradeoffs

Lexical scoring is fast, dependency-free, and fully replayable, but it matches wording rather than meaning.
A paraphrase with no shared vocabulary is missed, so the evidence thresholds are conservative and an answerable question may still fall back.
That is deliberate: a false `INSUFFICIENT_EVIDENCE` is cheaper than a fluent unsupported answer.

## Project layout

```text
main.py                    CLI entry point
validate.py                artifact and cross-reference checks
rag_pipeline/models.py     dataclasses and artifact shapes
rag_pipeline/io_utils.py   strict JSON loading, atomic stable writes
rag_pipeline/retrieval.py  chunking, tokenization, lexical hybrid ranking
rag_pipeline/generation.py extractive grounded answerer
rag_pipeline/validation.py citation, support, and unsupported-claim gate
rag_pipeline/pipeline.py   stage orchestration and run summary
tests/                     unit and end-to-end tests
```

## Known limitations

- Sentence selection quotes evidence instead of synthesizing an answer, so answers are terse.
- Prefix matching is a crude morphology stand-in; irregular forms such as `paid` / `pay` do not match.
- The ambiguity rule compares retrieval scores, not claims, so a genuine conflict between two similarly scored documents is detected only through that score gap.
- The validator cannot detect a sentence that is supported but irrelevant to the question.
- `run_summary.md` picks the hardest query as the one with the lowest top retrieval score, which is a heuristic, not a ground-truth difficulty label.

## Licence

[MIT](LICENSE)
