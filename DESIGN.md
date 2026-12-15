# Design notes: replayable local RAG pipeline

This document records the design decisions behind the pipeline implemented in this repository.
It is written to be read without opening the code: it states the contracts, the scoring and answer policies, the tradeoffs, and the evidence used to verify the implementation.

## Problem

Support questions must be answered from a fixed, local knowledge base with citations, and unsupported answers must be refused instead of guessed.
The inputs are `kb_documents.json` and `queries.json` at the repository root.
An evaluator may replace both files with fixtures that use different IDs, wording, and ordering, so nothing may depend on the samples.
The pipeline must run from a clean checkout with no network access, API key, hosted model, or vector database, and must leave inspectable artifacts on disk.

## Goals

- Deterministic: the same inputs produce byte-identical artifacts on every run.
- Grounded: every confident answer quotes retrieved evidence and cites the exact `doc_id` values that supplied it.
- Conservative: weak, missing, or ambiguous evidence produces `INSUFFICIENT_EVIDENCE`, not a fluent guess.
- Inspectable: retrieval, pre-validation reasoning, validation issues, and final responses are separate, stable files.
- Data-driven: no branch may key on a sample `doc_id`, `query_id`, question wording, or input order.

## Non-goals

- Semantic search, embeddings, or synonym understanding.
- Multi-sentence synthesis or summarization beyond quoting evidence.
- Conversation state, streaming, HTTP serving, or a UI.
- Learning, fine-tuning, or persisting anything between runs.

## Stack

Python 3.11+, standard library only at runtime (`json`, `re`, `math`, `pathlib`, `dataclasses`, `typing`, `collections`), `pytest` as the only development dependency.
LangChain, LlamaIndex, embedding APIs, and vector databases are rejected because they add setup, nondeterminism, and untestable surface for a bounded fixture-based task.

## Architecture

```text
main.py                  CLI: parse flags, run pipeline, report counts
validate.py              artifact and cross-reference verification
rag_pipeline/models.py   dataclasses, fallback constant, artifact shapes
rag_pipeline/io_utils.py strict loaders, atomic stable writers
rag_pipeline/retrieval.py chunking, tokenization, lexical hybrid ranking
rag_pipeline/generation.py extractive answerer
rag_pipeline/validation.py citation, support, unsupported-claim gate
rag_pipeline/pipeline.py stage orchestration and run summary
```

Data flows one way: files -> `Document`/`Query` records -> `Chunk` index -> ranked `RetrievedChunk` list per query -> candidate `Answer` -> validated `Answer` -> artifacts.
Generation never sees any text that retrieval did not return, and validation never sees a candidate that generation did not produce.

## Input contracts

`kb_documents.json` is a non-empty array of `{doc_id, title, text}` objects.
`queries.json` is a non-empty array of `{query_id, question}` objects.
The loader rejects malformed JSON, non-array payloads, empty arrays, missing or non-string fields, empty field values, and duplicate IDs.
Fixtures are never silently repaired: a broken evaluator input must fail loudly with a message naming the file and record.

## Retrieval design

Documents are split on blank lines into paragraphs, then into sentences, then packed greedily into chunks of at most 60 words.
A sentence is never split unless it alone exceeds 120 words, in which case it is hard-wrapped at 60.
Every chunk keeps `doc_id`, title, and its own index so answers cannot lose provenance and tie-breakers stay stable.

Tokenization lowercases text, extracts `[a-z0-9]+` words, drops a fixed stop-word list and single stray letters, and keeps numerals.
Numbers are deliberately preserved because support answers usually hinge on day counts, limits, and amounts.

The score is an additive sum with four transparent parts:

```text
term_overlap = sum over distinct query terms of (1 + log tf) * idf(term)
title_bonus  = 1.5 * sum of idf for matched query terms present in the title
phrase_bonus = (length of longest consecutive query-term run in the chunk) - 1
prefix_bonus = 0.4 * idf for a five-or-more-letter prefix match, e.g. reset/resets
```

IDF is computed over chunks, so a term that appears everywhere contributes little.
Sorting is by descending rounded score, then `doc_id`, then chunk index, which makes ties deterministic across runs and document orderings.
At most three results are returned.
Zero-score chunks remain visible in `retrieval_results.json` so a reviewer can see that retrieval ran, but only chunks at or above `EVIDENCE_SCORE_THRESHOLD = 2.0` are eligible to support an answer.

This is a lexical proxy for relevance, not semantics.
The threshold is deliberately conservative: a false fallback costs a support interaction, while a confident wrong answer costs trust.

## Generation design

Generation is extractive and single-sentence.
It selects the sentence from the top eligible chunk that maximizes IDF-weighted query-term coverage plus the phrase bonus, with a 2.5 bonus when a quantity-seeking question ("how many", "how long", "price") has a sentence containing a number.

An answer is emitted only if the sentence clears `MIN_SENTENCE_SCORE = 0.8` and covers at least 50 percent of the question's distinct content tokens (exact or prefix match).
Otherwise the answer is the fallback.

Two additional policies protect against false confidence:

1. Ambiguity: if the second eligible chunk comes from a different document and scores within 10 percent of the top chunk, the evidence is treated as ambiguous and the answer falls back.
2. Variation: if the question asks for one value and the top chunk contains a sentence saying the value depends on a plan, region, jurisdiction, or segment, that sentence is quoted with the prefix "The evidence does not give one universal value: " instead of quoting one branch of the policy.

The answer text is the quoted sentence followed by bracketed citations of the documents that supplied it.
Since only one sentence and one document are used, the citation set is always minimal.
The limitation prefix is treated as a known template by the validator, not as evidence.

Generation was originally designed with a second supporting sentence from a runner-up document.
That was removed after an end-to-end run produced a mixed answer that stitched a support-hours sentence to an unrelated password-reset sentence.
A single grounded sentence is a better trade than a richer answer that can silently mix topics.

## Validation design

Validation runs on every candidate before any final artifact is written.
The checks are ordered from cheapest to most expensive:

1. Fallback shape: `used_fallback` requires the answer to be exactly `INSUFFICIENT_EVIDENCE` with no citations.
2. Non-fallback shape: the answer must not be the fallback text and must have at least one citation.
3. Provenance: every citation must appear in that query's `retrieved_doc_ids` and must have retrieved text.
4. Support: at least 70 percent of the answer's content tokens must appear in the cited chunks, ignoring citation markers and the limitation prefix.
5. Facts: every number, ISO date, month name, and policy term in the answer must appear in the cited evidence.

A failing candidate is replaced by the fallback and the original issues are preserved in `validation_report.json` with `passed: false` and `final_used_fallback: true`.
`answers.json` and `final_responses.json` therefore only ever contain post-validation state.

The validator is a safety gate, not a semantic judge.
It can prove grounding in cited text, not relevance of that text to the question.
This limitation is stated in the README and in the run summary.

## Artifacts

| File | State |
| --- | --- |
| `retrieval_results.json` | Per-query top-three chunks with score and rank. |
| `answers.json` | Post-validation answers with retrieved IDs and citations. |
| `validation_report.json` | Per-query pass flag, issues, and final fallback flag. |
| `final_responses.json` | Downstream subset of validated answers only. |
| `run_summary.md` | Method, tradeoff, hardest query, per-query outcome table. |

All JSON is written with sorted keys, two-space indentation, and a trailing newline through a temp file plus `os.replace`.
That gives atomic replacement and byte-stable reruns, which is what makes "run twice and diff" a meaningful test.
No timestamps or run IDs are written anywhere, so determinism is not weakened by metadata.

## Determinism and order independence

- Chunking depends only on document text.
- IDF depends on the set of chunks, not their order.
- Sorting has explicit tie-breakers, so equal scores cannot float.
- Rounded scores are used for ordering, avoiding last-bit float differences in comparisons.
- Tests reverse document order and assert identical per-query rankings, and compare artifact bytes across two runs.

## Error handling

Input errors raise `InputError` with the file and record position and exit with status 2.
Artifact writes are atomic, so an interrupted run leaves the previous artifacts intact rather than a truncated file.
`validate.py` exits 1 and lists every problem when artifacts are missing, stale, malformed, or inconsistent with each other.

## Test plan

Unit tests cover tokenization (stop words, punctuation, numbers), chunking (short and long documents, word budget, identity preservation), ranking relevance on the sample set, determinism, order independence, the three-result cap, zero-score visibility, extractive fidelity, the variation policy, the ambiguity policy, every validator rule, and the downgrade transformation.

Integration tests run the full pipeline on a temporary fixture set with renamed IDs, reordered documents, and paraphrased questions.
They assert that all artifacts exist and parse, that every query has retrieval and an answer, that `final_responses.json` is exactly the projection of validated answers, that a second run is byte-identical, and that `validate.py` flags a tampered answer.

## Acceptance evidence

- `python main.py`, `python validate.py`, and `python -m pytest -q` pass in a fresh virtual environment.
- 36 tests pass.
- Two consecutive runs produce identical bytes for all artifacts.
- Sample corpus: 5 of 8 questions answered with citations, 3 fallbacks, 0 validator downgrades at the default thresholds.

## Known limitations

- Lexical overlap misses pure paraphrases and irregular morphology such as paid/pay.
- Sentence-level quoting yields terse answers and cannot combine constraints from two documents.
- The ambiguity rule uses retrieval score gaps as a proxy for conflicting claims.
- Thresholds were calibrated on the sample corpus plus test fixtures and may need retuning for a very different knowledge base.
- The validator cannot detect a sentence that is supported by the cited chunk but does not answer the question.

## Future work

- Learn thresholds from a labelled fixture set instead of constants.
- Add a second retrieval pass over sentence-level chunks for very long documents.
- Add a synonym layer sourced from the knowledge base itself, not a downloaded model.
- Add a CI job that runs the pipeline twice and diffs the artifacts.
