"""Render the evaluation results as Markdown."""


def _cell(value: object) -> str:
    if value is None:
        return "n/a"
    return f"{value:.3f}" if isinstance(value, float) else str(value)


def _table(headers: list[str], rows: list[list[object]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(_cell(v) for v in row) + " |" for row in rows]
    return "\n".join(lines)


def _label(run: dict) -> str:
    return run["mode"] + (" + rerank" if run.get("rerank") else "")


def render(report: dict) -> str:
    meta = report["metadata"]
    parts = ["# Evaluation report", _table(["setting", "value"], [list(i) for i in meta.items()])]

    retrieval = report["retrieval"]
    names = list(retrieval[0]["metrics"])
    parts += [
        "## Retrieval",
        _table(
            ["chunking", "retrieval", *names],
            [[r["strategy"], _label(r), *r["metrics"].values()] for r in retrieval],
        ),
    ]
    if calibration := report.get("calibration"):
        parts += [
            "## Abstention threshold",
            "Tuned on the same questions it is measured on, so treat it as optimistic.",
            _table(list(calibration), [list(calibration.values())]),
        ]

    generation = report.get("generation", [])
    if generation:
        names = list(generation[0]["metrics"])
        parts += [
            "## Generation",
            _table(
                ["metric", *[f"{g['strategy']} / {g['mode']}" for g in generation]],
                [[n, *[g["metrics"][n] for g in generation]] for n in names],
            ),
        ]

    parts.append("## Failures")
    failures = []
    for run in retrieval:
        if run["mode"] == "hybrid" and run["rerank"]:
            missed = [r["id"] for r in run["per_question"] if r["recall@5"] < 1]
            failures.append(
                f"- Retrieval, {run['strategy']}: passage missing from the top 5 for "
                f"{', '.join(missed) or 'none'}."
            )
    for run in generation:
        for row in run["per_question"]:
            unanswerable = row["category"] == "unanswerable"
            if "error" in row:
                problem = row["error"]
            elif unanswerable and not row["refused"]:
                problem = "answered a question that has no answer in the corpus"
            elif not unanswerable and row["refused"]:
                problem = "refused although the corpus has the answer"
            elif row["correct"] is False:
                problem = f"wrong answer: {row.get('correct_reason', '')}"
            elif row["faithful"] is False:
                problem = f"unfaithful: {row.get('faithful_reason', '')}"
            else:
                continue
            flat = " ".join(problem.split())
            failures.append(f"- {run['strategy']} / {run['mode']}, `{row['id']}`: {flat}")
    parts.append("\n".join(failures) or "None.")
    return "\n\n".join(parts) + "\n"
