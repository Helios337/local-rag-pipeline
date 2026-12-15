# Run summary

## Retrieval method

The knowledge base held 7 documents, split into sentence-aligned chunks of at most 60 words. Each query is tokenized (lowercase words, punctuation and stop words removed, numbers kept) and every chunk is scored with an additive lexical hybrid: IDF-weighted term overlap, a larger bonus for query terms in the title, a bonus for the longest run of consecutive query terms, and a small prefix bonus for simple morphology such as reset/resets. The top 3 chunks are kept, sorted by score with doc_id and chunk index as tie-breakers, and a chunk must reach 2.0 to support an answer.

## Tradeoff

Lexical scoring is fast, dependency-free, and byte-for-byte replayable, but it matches wording rather than meaning. A paraphrase with no shared vocabulary is missed, which is why the evidence threshold is conservative and low-scoring questions fall back instead of producing a fluent guess.

## Hardest sample query

`Q7` had the weakest top score (0.000) and was fallback: "Do you offer a student discount?"

A weak top score means the question shares little wording with the knowledge base, so it is where a lexical retriever is least trustworthy.

## Per-query outcome

| query_id | top doc | top score | outcome |
| --- | --- | --- | --- |
| Q1 | D1 | 16.359 | answered |
| Q2 | D2 | 21.084 | answered |
| Q3 | D4 | 11.649 | answered |
| Q4 | D3 | 17.596 | answered |
| Q5 | D5 | 19.282 | answered |
| Q6 | D6 | 3.844 | fallback |
| Q7 | D1 | 0.000 | fallback |
| Q8 | D7 | 5.199 | fallback |

Answered from evidence: 5 of 8. Downgraded by the validator: 0. Average top score: 11.877.
