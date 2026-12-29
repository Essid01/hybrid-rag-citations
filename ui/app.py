"""Streamlit interface. It only talks to the HTTP API."""

import os
import re

import httpx
import streamlit as st

API_URL = os.environ.get("API_URL", "http://localhost:8000")
MARKER = re.compile(r"(?<![\w\]])\[(\d+)\]")
CODE = re.compile(r"(```.*?```|`[^`\n]*`)", re.DOTALL)


def link_citations(answer: str, anchor: str) -> str:
    """Turn [n] into links to the sources, leaving code untouched."""
    parts = CODE.split(answer)
    parts[::2] = [MARKER.sub(rf"[\\[\1\\]](#{anchor}-\1)", part) for part in parts[::2]]
    return "".join(parts)


def call(path: str, payload: dict) -> dict | None:
    try:
        response = httpx.post(f"{API_URL}{path}", json=payload, timeout=180)
        response.raise_for_status()
        return response.json()
    except httpx.HTTPStatusError as error:
        st.error(error.response.json().get("detail", str(error)))
    except httpx.HTTPError as error:
        st.error(f"API unreachable at {API_URL}: {error}")
    return None


def show_chunks(trace: dict, anchor: str) -> None:
    st.caption(f"Retrieval confidence {trace['confidence']:.2f}")
    for result in trace["results"]:
        chunk = result["chunk"]
        section = " > ".join(chunk["heading_path"])
        st.subheader(f"[{result['rank']}] {chunk['doc_id']}", anchor=f"{anchor}-{result['rank']}")
        rerank = result["rerank_score"]
        st.caption(
            f"{section} | dense rank {result['dense_rank'] or '-'} | "
            f"BM25 rank {result['sparse_rank'] or '-'} | RRF {result['fusion_score']:.4f} | "
            f"rerank {'-' if rerank is None else f'{rerank:.3f}'}"
        )
        with st.expander("Passage"):
            st.text(chunk["text"])


def show_answer(result: dict, anchor: str) -> None:
    if result["status"] == "abstained":
        st.warning(result["answer"])
        for item in result["missing"]:
            st.markdown(f"- {item}")
    else:
        st.markdown(link_citations(result["answer"], anchor))
    for column, (name, value) in zip(st.columns(4), result["confidence"].items(), strict=True):
        column.metric(name.replace("_", " "), f"{value:.0%}")
    unsupported = [c for c in result["citations"] if not c["supported"]]
    for citation in unsupported:
        st.error(f"Unsupported citation [{citation['number']}]: {citation['claim']}")
    if result["citations"] and not unsupported:
        st.success("Every citation was verified against its source.")
    show_chunks(result["trace"], anchor)


def main() -> None:
    st.set_page_config(page_title="Hybrid RAG", layout="wide")
    st.title("Hybrid RAG with verified citations")
    with st.sidebar:
        generate = st.toggle("Generate an answer (needs an API key)", value=True)
        compare = st.toggle("Compare hybrid and dense side by side")
        rerank = st.toggle("Rerank", value=True)

    question = st.text_input("Question about the FastAPI documentation")
    if not st.button("Ask", type="primary") and "shown" not in st.session_state:
        return
    if not question:
        return

    modes = ["hybrid", "dense"] if compare else ["hybrid"]
    path = "/v1/ask" if generate else "/v1/search"
    # Keep results across reruns: following a citation link must not call the model again.
    key = (question, tuple(modes), path, rerank)
    if st.session_state.get("shown") != key:
        payloads = [{"question": question, "mode": m, "rerank": rerank} for m in modes]
        st.session_state.results = [call(path, payload) for payload in payloads]
        st.session_state.shown = key
    for column, mode, result in zip(
        st.columns(len(modes)), modes, st.session_state.results, strict=True
    ):
        with column:
            st.header(mode)
            if result and generate:
                show_answer(result, mode)
            elif result:
                show_chunks(result, mode)


main()
