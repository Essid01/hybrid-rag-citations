# Evaluation set

The evaluation set is [`questions.yaml`](questions.yaml); the format is illustrated by
[`questions.example.yaml`](questions.example.yaml).

| Category | Questions | What it tests |
|---|---|---|
| `simple` | 24 | One passage answers the question. |
| `multi_hop` | 14 | The answer needs passages from two documents. |
| `unanswerable` | 12 | Plausible questions the documentation does not answer. |
| `ambiguous` | 8 | Underspecified questions. |

Guidelines:

- Phrase questions as a user would, without copying the wording of the page: copied wording
  favours BM25 and biases the comparison.
- Mix questions naming an identifier (`response_model`) with questions describing a need.
- Spread them across tutorial, advanced, how-to and deployment pages.
- Include some answers that live in code samples.
- Make unanswerable questions close to the topic, not absurd.

Each passage is located by `section` (heading path, subsections included) or by an exact
`quote` of the normalised text. Passages do not depend on the chunking strategy.

```bash
python -m hybrid_rag.evaluation sections tutorial/body.md   # list the sections of a page
python -m hybrid_rag.evaluation validate                    # check every annotation
python -m hybrid_rag.evaluation run --retrieval-only        # no API key needed
python -m hybrid_rag.evaluation run                         # full report, calls Claude
```

Reports are written to `eval/reports/`.
