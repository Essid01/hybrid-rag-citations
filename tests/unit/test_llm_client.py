"""The real client against a local stand-in for the API: no key, no network."""

import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest
from pydantic import BaseModel

from hybrid_rag.llm.client import AnthropicLLMClient, LLMError


class Answer(BaseModel):
    text: str


class Server(HTTPServer):
    requests: list[dict]
    stop_reason: str


class Handler(BaseHTTPRequestHandler):
    server: Server

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.requests.append(json.loads(body))
        reply = {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "test-model",
            "content": [{"type": "text", "text": '{"text": "ok"}'}],
            "stop_reason": self.server.stop_reason,
            "stop_sequence": None,
            "usage": {"input_tokens": 12, "output_tokens": 3},
        }
        data = json.dumps(reply).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> Iterator[Server]:
    instance = Server(("127.0.0.1", 0), Handler)
    instance.requests, instance.stop_reason = [], "end_turn"
    threading.Thread(target=instance.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{instance.server_port}")
    yield instance
    instance.shutdown()


def call() -> tuple[Answer, object]:
    client = AnthropicLLMClient(api_key="test-key")
    return client.structured(Answer, system="rules", prompt="question", model="claude-sonnet-5-6")


def test_requests_structured_output_without_forced_tool_or_temperature(server: Server) -> None:
    result, usage = call()

    assert result.text == "ok"
    assert (usage.input_tokens, usage.output_tokens) == (12, 3)
    [request] = server.requests
    assert request["output_config"]["format"]["type"] == "json_schema"
    assert not {"tools", "tool_choice", "temperature"} & set(request)
    assert request["messages"] == [{"role": "user", "content": "question"}]


@pytest.mark.parametrize("stop_reason", ["refusal", "max_tokens"])
def test_unusable_responses_raise(server: Server, stop_reason: str) -> None:
    server.stop_reason = stop_reason

    with pytest.raises(LLMError, match=stop_reason):
        call()
