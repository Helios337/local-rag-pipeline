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
- Inspectable: retrieval, post-validation answers, validation issues, and final responses are separate, stable files.
- Data-driven: no branch may key on a sample `doc_id`, `query_id`, question wording, or input order.

## Non-goals

- Semantic search, embeddings, or synonym understanding.
- Multi-sentence synthesis or summarization beyond quoting evidence.
- Conversation state, streaming, HTTP serving, or a UI.
- Learning, fine-tuning, or persisting anything between runs.

## Stack

Python 3.11+, standard library only at runtime (`json`, `re`, `math`, `pathlib`, `dataclasses`, `typing`, `collections`), `pytest` as the only development dependency.
LangChain, LlamaIndex, embedding APIs, and vector databases are rejected because they add setup, nondeterminism, and untestable surface for a bounded fixture-based task.

## System overview

```mermaid
flowchart TD
    KB["kb_documents.json"] --> LOAD["load_documents<br/>strict validation"]
    QS["queries.json"] --> LOADQ["load_queries<br/>strict validation"]
    LOAD --> CHUNK["chunk_document<br/>paragraph, then sentence"]
    CHUNK --> INDEX["build_index<br/>tokens + IDF per chunk"]
    LOADQ --> RET["retrieve<br/>top 3 per query"]
    INDEX --> RET
    RET --> RR["retrieval_results.json"]
    RET --> GEN["generate_answer<br/>single extracted sentence"]
    GEN -->|"eligible evidence"| CAND["candidate answer<br/>sentence + citation"]
    GEN -->|"no eligible evidence"| FB["INSUFFICIENT_EVIDENCE"]
    CAND --> VAL["validate_answer"]
    FB --> VAL
    VAL -->|"checks pass"| KEEP["answer unchanged"]
    VAL -->|"any check fails"| DOWN["downgrade to fallback<br/>issues retained"]
    KEEP --> ANS["answers.json"]
    DOWN --> ANS
    ANS --> REP["validation_report.json"]
    ANS --> FIN["final_responses.json"]
    ANS --> SUM["run_summary.md"]
```

The pipeline is a straight line with two refusal points.
Retrieval decides what evidence exists, generation decides whether that evidence supports an answer, and validation decides whether the candidate answer is allowed to ship.
Each stage can only remove confidence; nothing later in the pipeline can turn a fallback back into an answer.

## Run sequence

```mermaid
sequenceDiagram
    participant CLI as main.py
    participant P as pipeline
    participant IO as io_utils
    participant R as retrieval
    participant G as generation
    participant V as validation
    CLI->>P: run_pipeline(kb path, queries path, out dir)
    P->>IO: load_documents, load_queries
    IO-->>P: validated records, or InputError
    P->>R: build_index(documents)
    R-->>P: chunks, token lists, IDF table
    loop every query in input order
        P->>R: retrieve(index, query)
        R-->>P: ranked RetrievedChunk list, at most 3
        P->>G: generate_answer(query, results)
        G-->>P: Answer, either quoted or fallback
        P->>V: validate_answer(answer, results)
        V-->>P: issues, and a possibly downgraded Answer
    end
    P->>IO: atomic writes of the five artifacts
    P-->>CLI: counts for the console summary
```

The order is fixed and every query is processed independently.
One query's retrieval cannot influence another's, which keeps results reproducible and makes the artifacts diffable per question.

## Module dependencies

```mermaid
graph LR
    CLI["main.py"] --> PIPE["pipeline"]
    VC["validate.py"] --> PIPE
    VC --> VAL["validation"]
    VC --> RET["retrieval"]
    PIPE --> IO["io_utils"]
    PIPE --> RET
    PIPE --> GEN["generation"]
    PIPE --> VAL
    IO --> MOD["models"]
    RET --> MOD
    GEN --> MOD
    GEN --> RET
    VAL --> MOD
    VAL --> RET
```

Dependencies point downward only: `models` knows nothing, `retrieval` owns text analysis, `generation` and `validation` consume retrieval helpers, and `pipeline` is the only module that knows about files.
`validate.py` is a separate entry point that deliberately re-runs validation instead of trusting `validation_report.json`, so a tampered artifact is caught rather than believed.

## Stage 1: load and validate inputs

`load_documents` and `load_queries` are strict and fail with `InputError` naming the file and record position when they see malformed JSON, a non-array payload, an empty array, a missing or non-string field, an empty field value, or a duplicate ID.
Nothing is repaired, defaulted, or skipped.
An evaluator fixture with a typo should stop the run, because silently dropping a document would produce answers with no way to notice the missing evidence.
The CLI maps `InputError` to exit status 2 so scripts can distinguish bad input from a failed assertion.

## Stage 2: chunking

Each document is split on blank lines into paragraphs, then into sentences on `(?<=[.!?])\s+|\n+`, then packed greedily into chunks of at most 60 words.
A sentence longer than 120 words is hard-wrapped at 60 words as a last resort.
Every chunk carries `doc_id`, `title`, and `chunk_index`.

Chunking exists for two reasons.
Long documents would otherwise produce an unwieldy `chunk_text` that cannot be quoted in one sentence, and packing several sentences together gives the answerer local context and gives the phrase bonus a chance to match multi-word questions.
The 60 and 120 word limits are a tradeoff: smaller chunks score more precisely but lose shared context, larger chunks retrieve better but quote worse.

Chunk identity is preserved deliberately.
The answerer only ever sees chunk text, and the validator re-derives evidence from the same chunk, so `doc_id` must survive the split unchanged.

## Stage 3: index and IDF

`build_index` computes a token multiset per chunk, a title token set per chunk, and an inverse document frequency table over chunks:

```text
idf(term) = log(1 + N / df(term))
```

`N` is the number of chunks and `df` is the number of chunks containing the term.
With the seven sample chunks this yields 2.079 for a term in one chunk, 1.504 for two chunks, 1.204 for three, and 1.012 for four.
IDF is what makes "withdrawal" heavier than "support" in a support corpus, without any hand-written keyword list.

## Stage 4: scoring and ranking

The score is an additive sum of four inspectable parts:

```text
score = body_overlap
      + title_bonus
      + phrase_bonus
      + prefix_bonus

body_overlap  = sum over distinct query terms of (1 + log tf) * idf(term)
title_bonus   = 1.5 * idf(term) for every distinct query term present in the title
phrase_bonus  = (longest run of consecutive query terms found in the chunk) - 1
prefix_bonus  = 0.4 * idf(term) when a five-or-more-letter term matches as a prefix
```

```mermaid
flowchart TD
    QT["query tokens"] --> BO["body overlap<br/>(1 + log tf) * idf"]
    QT --> TB["title bonus<br/>1.5 * idf for title terms"]
    QT --> PB["phrase bonus<br/>longest run minus 1"]
    QT --> XB["prefix bonus<br/>0.4 * idf, 5+ letters"]
    BO --> SCORE["chunk score"]
    TB --> SCORE
    PB --> SCORE
    XB --> SCORE
    SCORE --> GATE{"score >= 2.0"}
    GATE -->|"no"| VIS["visible in retrieval_results.json<br/>ineligible as evidence"]
    GATE -->|"yes"| ELIG["eligible evidence"]
```

Design notes on each component:

- Body overlap uses a logarithmic term frequency so a word repeated ten times does not dominate a chunk, and IDF so rare words dominate common ones.
- Title bonus is independent of the body: a title is the curated summary of the chunk, so a title match counts even when the body never repeats the word.
- Phrase bonus rewards exact multi-word adjacency. Stop words are removed before this check, so "data export" still matches "data, then export".
- Prefix bonus handles simple morphology such as "reset" against "resets" or "export" against "exports". It requires five or more letters so short words cannot match by accident.

Ranking is `(-round(score, 6), doc_id, chunk_index)`.
Rounding before comparison prevents last-bit float differences from reordering ties, and the ID tie-breakers mean equal scores are still ordered by data, never by input position.
At most three results are returned; fewer only when the corpus has fewer chunks.
Zero-score chunks stay in the output so a reviewer can see that retrieval ran and found nothing lexically related.

### Worked example: "How long does a data export take to prepare?"

Retrieval picks D5 "Data export" with score 19.282.
Dictionary words in the query are `long`, `data`, `export`, `take`, `prepare`; `long` does not appear in the chunk.

| Component | Calculation | Value |
| --- | --- | --- |
| body overlap, `data` | `(1 + log 2) * 2.079` | 3.521 |
| body overlap, `export` | `(1 + log 3) * 2.079` | 4.364 |
| body overlap, `take` | `(1 + log 1) * 2.079` | 2.079 |
| body overlap, `prepare` | `(1 + log 1) * 2.079` | 2.079 |
| title bonus | `1.5 * (2.079 + 2.079)` for `data`, `export` | 6.238 |
| phrase bonus | `data, export` adjacent after stop-word removal | 1.000 |
| total | | 19.282 |

The runner-up scores far below, so the ambiguity rule does not trigger.

## Stage 5: answer generation

Generation never reads documents; it only sees the retrieved chunks.
The decision order is:

```mermaid
flowchart TD
    START["retrieved chunks"] --> ELIG{"any chunk >= 2.0?"}
    ELIG -->|"no"| FB1["INSUFFICIENT_EVIDENCE"]
    ELIG -->|"yes"| AMB{"second eligible doc within 10%<br/>of the top score?"}
    AMB -->|"yes"| FB2["INSUFFICIENT_EVIDENCE<br/>ambiguous evidence"]
    AMB -->|"no"| SENT["score every sentence<br/>idf-weighted matches + phrase bonus<br/>+ 2.5 for quantity questions with a number"]
    SENT --> VAR{"value-seeking question<br/>and variation sentence found?"}
    VAR -->|"yes"| LIM["quote the variation sentence<br/>prefixed with the limitation phrase"]
    VAR -->|"no"| GATE{"best sentence >= 0.8<br/>and coverage >= 0.5?"}
    GATE -->|"no"| FB3["INSUFFICIENT_EVIDENCE"]
    GATE -->|"yes"| ANS["verbatim sentence + [doc_id]"]
```

The sentence score reuses IDF and the phrase helper, so a sentence containing rare question terms beats a sentence that merely shares a common word.
Coverage is the fraction of distinct question terms that the sentence contains, either exactly or by five-letter prefix.
The 2.5 bonus exists because quantity questions ("how long", "how many", "what price") are answered by the sentence with the number, and without the bonus the settings instructions often outscored the limit sentence.

The value-seeking branch implements the rule that a universal-looking question must not be answered with one branch of a segmented policy.
For "How many days is the refund window?" the evidence says the window depends on the plan, so the answer quotes "The refund window depends on your plan." with the prefix "The evidence does not give one universal value: " rather than picking 7 or 30 days.

The answer is one sentence and one citation.
An earlier design stitched two sentences from two documents; an end-to-end run produced a mixed answer that joined a support-hours sentence to an unrelated password-reset sentence.
Since the evaluator rewards groundedness over fluency, the single-sentence design won.

### Worked example: sentence selection for the export question

| Sentence | Score | Coverage | Matched terms |
| --- | --- | --- | --- |
| "Account owners can export account data from Settings, then Data, then Export." | 5.159 | 0.40 | `data`, `export`, phrase run |
| "The export is created as a ZIP archive and a download link is emailed when it is ready." | 2.079 | 0.20 | `export` |
| "Exports larger than 5 GB take up to 24 hours to prepare." | 8.738 | 0.60 | `export` by prefix, `take`, `prepare`, number bonus |

The third sentence wins on score and clears the 0.5 coverage gate, so the final answer is that sentence plus `[D5]`.
The first sentence would have been a worse answer even though it has higher raw retrieval support, because it describes where the feature lives rather than how long it takes.

### The false-confidence case

For "Can I pay for my subscription with Bitcoin?" retrieval returns D7 at 5.199.
The only matched term is `subscription`, which is also in the title.
The best sentence reaches 2.079 and coverage 0.33, so generation refuses and emits the fallback.
This is the intended behavior: a related document is not evidence for a payment method question.

## Stage 6: validation

Validation runs on every candidate before any artifact is written, and it re-derives its own evidence from the retrieved chunks rather than trusting the answer.
The checks, in order:

| Check | What it rejects | Why it exists |
| --- | --- | --- |
| Fallback shape | fallback text with citations, or non-exact fallback wording | downstream code should match one literal |
| Non-fallback shape | an answer with no citations | an uncited claim cannot be audited |
| Citation provenance | a citation missing from `retrieved_doc_ids` | the answerer must not invent sources |
| Support coverage | fewer than 70 percent of answer terms in the cited text | the sentence must be traceable to the chunk |
| Numbers | a number absent from the cited text | the most damaging hallucination |
| Dates and months | an ISO date or month name absent from the cited text | policy answers often hinge on dates |
| Policy terms | `must`, `may`, `cannot`, `required`, `prohibited`, and similar verbs absent from the cited text | these words change the meaning of a policy |

Citation markers and the limitation prefix are removed before the coverage check because they are template text, not evidence.
A failing answer is replaced by exactly `INSUFFICIENT_EVIDENCE` with no citations, and the original issues are recorded with `passed: false` and `final_used_fallback: true`.
The validator is a safety gate, not a semantic judge: it can prove that a sentence came from the cited chunk, not that the sentence answers the question.

## Stage 7: artifacts

```mermaid
flowchart LR
    KB["kb_documents.json"] --> RET["retrieval_results.json"]
    Q["queries.json"] --> RET
    RET --> CAND["candidate answers<br/>in memory"]
    CAND --> VAL["validation_report.json"]
    CAND --> ANS["answers.json<br/>post-validation"]
    ANS --> FIN["final_responses.json<br/>downstream subset"]
    RET --> SUM["run_summary.md"]
    ANS --> SUM
    VAL --> SUM
```

| File | State | Reader |
| --- | --- | --- |
| `retrieval_results.json` | Per-query top three chunks with score and rank, including zero-score results. | Reviewer checking recall. |
| `answers.json` | Post-validation answers with retrieved IDs, citations, and fallback flag. | Reviewer checking grounding. |
| `validation_report.json` | Per-query pass flag, issues, and final fallback flag. | Reviewer checking why an answer was refused. |
| `final_responses.json` | Downstream subset of validated answers only. | Any consumer that should never see a rejected candidate. |
| `run_summary.md` | Method, tradeoff, hardest query, per-query outcome table. | A human reading one page. |

There is no separate file for candidate answers.
Writing `answers.json` once, with post-validation content, removes the drift risk where a candidate file and a final file disagree.
All JSON is written with sorted keys, two-space indentation, and a trailing newline, through a temporary file plus `os.replace`.
That makes each write atomic and each rerun byte-identical.
No timestamps or run identifiers are written anywhere.

## Determinism and order independence

- Chunking depends only on document text.
- IDF depends on the set of chunks, not their order.
- Ranking uses explicit tie-breakers, so equal scores cannot float.
- Scores are rounded before comparison, avoiding float noise in ties.
- Iteration follows input order, but no decision depends on position.
- Tests reverse document order and compare per-query rankings, and compare artifact bytes across two runs.

## Answer lifecycle

```mermaid
stateDiagram-v2
    [*] --> Retrieved
    Retrieved --> Fallback: no chunk clears 2.0
    Retrieved --> Candidate: top chunk clears 2.0
    Candidate --> Fallback: ambiguity or coverage gate fails
    Candidate --> Confident: sentence selected and quoted
    Confident --> Fallback: validator rejects
    Confident --> Final: validator accepts
    Fallback --> Final: recorded, with issues if downgraded
    Final --> [*]
```

The lifecycle shows why the artifacts cannot contradict each other: there is exactly one transition into `Final`, and every rejection is recorded before it.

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
- The answered questions cover password reset, withdrawal review, refund window with a stated limitation, two-factor setup, and export duration.
- The fallbacks cover a Sunday support question with partial coverage, an unsupported student discount, and an unsupported Bitcoin payment method.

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
