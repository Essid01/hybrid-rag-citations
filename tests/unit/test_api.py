from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from hybrid_rag.api.app import create_app
from hybrid_rag.config import Settings
from hybrid_rag.indexing.embedder import HashEmbedder
from hybrid_rag.retrieval.reranker import OverlapReranker
from hybrid_rag.service import RagService
from tests.fakes import FakeLLM
from tests.unit.test_generation import script


def make_client(tmp_path: Path, **settings: object) -> TestClient:
    values = {"data_dir": tmp_path / "data", "cache_dir": tmp_path / "cache", **settings}
    service = RagService(
        Settings(_env_file=None, **values),
        embedder=HashEmbedder(),
        reranker=OverlapReranker(),
        llm=FakeLLM(script("Background tasks run after the response [1].")),
    )
    return TestClient(create_app(service), base_url="http://localhost:8000")


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    return make_client(tmp_path, llm_model="gen", judge_model="judge")


DOC = b"# Tasks\n\nBackground tasks run after the response is sent."


def upload(client: TestClient, name: str = "tasks.md", content: bytes = DOC):
    return client.post("/v1/ingest", files=[("files", (name, content))])


def test_ingest_list_and_ask(client: TestClient) -> None:
    assert upload(client).json()["documents"] == 1

    documents = client.get("/v1/documents").json()
    assert [(d["doc_id"], d["title"]) for d in documents] == [("uploads/tasks.md", "Tasks")]

    body = client.post("/v1/ask", json={"question": "When do background tasks run?"}).json()
    assert body["status"] == "answered"
    assert body["citations"][0]["supported"] is True
    assert body["sources"][0]["doc_id"] == "uploads/tasks.md"
    assert 0 <= body["confidence"]["overall"] <= 1


def test_search_needs_no_model(tmp_path: Path) -> None:
    client = make_client(tmp_path)
    upload(client)

    trace = client.post("/v1/search", json={"question": "background tasks"}).json()
    assert trace["results"][0]["chunk"]["doc_id"] == "uploads/tasks.md"

    response = client.post("/v1/ask", json={"question": "background tasks"})
    assert response.status_code == 503
    assert "LLM_MODEL" in response.json()["detail"]


def test_asking_before_ingestion_explains_what_to_do(client: TestClient) -> None:
    response = client.post("/v1/ask", json={"question": "anything"})

    assert response.status_code == 409
    assert "ingest" in response.json()["detail"]


@pytest.mark.parametrize(
    ("name", "content"), [("a.exe", b"x"), ("empty.md", b""), ("bad.pdf", b"nope")]
)
def test_bad_uploads_are_rejected_and_not_kept(
    client: TestClient, tmp_path: Path, name: str, content: bytes
) -> None:
    assert upload(client, name, content).status_code == 422
    assert not (tmp_path / "data" / "uploads" / name).exists()


def test_an_upload_name_cannot_escape_the_uploads_folder(
    client: TestClient, tmp_path: Path
) -> None:
    upload(client, "../../evil.md")

    assert (tmp_path / "data" / "uploads" / "evil.md").is_file()
    assert not (tmp_path / "evil.md").exists()


def test_openapi_lists_the_endpoints(client: TestClient) -> None:
    paths = client.get("/openapi.json").json()["paths"]

    assert {"/v1/ask", "/v1/search", "/v1/documents", "/v1/ingest", "/health"} <= set(paths)


@pytest.mark.parametrize("name", ["..", "folder/.."])
def test_an_upload_name_that_is_not_a_file_is_rejected(client: TestClient, name: str) -> None:
    assert upload(client, name).status_code == 422


@pytest.mark.parametrize("origin", ["http://evil.example", "null", "http://localhost:3000"])
def test_another_site_cannot_add_documents(client: TestClient, tmp_path: Path, origin: str) -> None:
    response = client.post(
        "/v1/ingest", files=[("files", ("tasks.md", DOC))], headers={"Origin": origin}
    )

    assert response.status_code == 403
    assert not (tmp_path / "data" / "uploads" / "tasks.md").exists()


def test_the_api_documentation_page_can_still_post(client: TestClient) -> None:
    response = client.post(
        "/v1/ingest",
        files=[("files", ("tasks.md", DOC))],
        headers={"Origin": "http://localhost:8000"},
    )

    assert response.status_code == 200


def test_an_unknown_host_name_is_rejected(client: TestClient) -> None:
    # A site that points its own domain name at 127.0.0.1 sends that name as the host.
    assert client.get("/health", headers={"Host": "evil.example:8000"}).status_code == 400


def test_the_name_used_between_containers_is_accepted(client: TestClient) -> None:
    assert client.get("/health", headers={"Host": "api:8000"}).status_code == 200
