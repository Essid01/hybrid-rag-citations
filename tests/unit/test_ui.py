"""The interface must never call the (billed) API unless the user asks."""

from pathlib import Path

import httpx
import pytest

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
APP = str(Path(__file__).parents[2] / "ui" / "app.py")
TRACE = {"confidence": 0.5, "results": []}


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    seen: list[str] = []

    def post(url: str, json: dict, timeout: float) -> httpx.Response:
        seen.append(json["question"])
        return httpx.Response(200, json=TRACE, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", post)
    return seen


def test_only_the_button_sends_a_question(calls: list[str]) -> None:
    app = AppTest.from_file(APP, default_timeout=30).run()
    app.sidebar.toggle[0].set_value(False).run()
    app.text_input[0].set_value("first").run()
    assert calls == []

    app.button[0].click().run()
    app.text_input[0].set_value("second").run()
    app.sidebar.toggle[2].set_value(False).run()

    assert calls == ["first"]
    assert not app.exception
