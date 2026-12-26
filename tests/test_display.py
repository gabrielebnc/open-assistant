import logging
import re
import socket
import struct
import threading
import time
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from openassistant.app import App, build_app
from openassistant.assistant import Assistant
from openassistant.config import Config, DisplayConfig, LightConfig, LLMConfig
from openassistant.contracts import Panel, PanelAction, ToolError
from openassistant.display import server as server_module
from openassistant.display.conversation import Conversation
from openassistant.display.server import DisplayServer

JSON = {"Content-Type": "application/json"}


class AddArgs(BaseModel):
    text: str
    count: int = 1


class Actions:
    def __init__(self) -> None:
        self.received: list[AddArgs] = []

    def add(self, args: AddArgs) -> None:
        self.received.append(args)

    def refuse(self, args: AddArgs) -> None:
        raise ToolError("not that")

    def crash(self, args: AddArgs) -> None:
        raise RuntimeError("boom")

    def panel(self) -> Panel:
        return Panel(
            "shopping",
            "Shopping",
            "list",
            lambda: {"items": [{"id": 1, "text": "milk", "done": False}]},
            {
                "add": PanelAction(AddArgs, self.add),
                "refuse": PanelAction(AddArgs, self.refuse),
                "crash": PanelAction(AddArgs, self.crash),
            },
        )


@contextmanager
def serving(*panels: Panel) -> Iterator[httpx.Client]:
    server = DisplayServer(panels, 0)
    try:
        with httpx.Client(base_url=server.url, trust_env=False) as client:
            yield client
    finally:
        server.close()


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port: int = sock.getsockname()[1]
        return port


def test_get_panels() -> None:
    with serving(Actions().panel()) as client:
        response = client.get("/panels")

    assert response.status_code == 200
    assert response.json() == {
        "version": 0,
        "panels": [
            {
                "name": "shopping",
                "title": "Shopping",
                "kind": "list",
                "data": {"items": [{"id": 1, "text": "milk", "done": False}]},
            }
        ],
    }


def test_a_change_ends_the_wait_of_a_display(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_module, "_WAIT_SECONDS", 8.0)
    server = DisplayServer([Actions().panel()], 0)
    try:
        with httpx.Client(base_url=server.url, trust_env=False) as client:
            start = time.monotonic()
            threading.Timer(0.2, server.refresh).start()
            assert client.get("/panels?version=0").json()["version"] == 1
            assert 0.1 < time.monotonic() - start < 4

            # A change that the display has missed is sent at once.
            assert client.get("/panels?version=0").json()["version"] == 1

            post = threading.Timer(
                0.2,
                lambda: httpx.post(
                    f"{server.url}/panels/shopping/add", json={"text": "tea"}, trust_env=False
                ),
            )
            post.start()
            assert client.get("/panels?version=1").json()["version"] == 2
            post.join()
            assert time.monotonic() - start < 6
    finally:
        server.close()


def test_wait_ends_without_a_change(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_module, "_WAIT_SECONDS", 0.2)

    with serving(Actions().panel()) as client:
        start = time.monotonic()
        content = client.get("/panels?version=0").json()

    assert time.monotonic() - start >= 0.2
    assert content["version"] == 0
    assert len(content["panels"]) == 1


def wait_for_threads(count: int) -> None:
    end = time.monotonic() + 3
    while threading.active_count() > count:
        assert time.monotonic() < end, "a request did not end in time"
        time.sleep(0.01)


def waiting_display(server: DisplayServer) -> socket.socket:
    """A connection whose request for the panels waits for a change."""
    port = int(server.url.rsplit(":", 1)[1])
    before = threading.active_count()
    display = socket.create_connection(("127.0.0.1", port))
    display.sendall(f"GET /panels?version=0 HTTP/1.0\r\nHost: 127.0.0.1:{port}\r\n\r\n".encode())
    end = time.monotonic() + 3
    while threading.active_count() == before:
        assert time.monotonic() < end, "the request did not arrive in time"
        time.sleep(0.01)
    time.sleep(0.1)
    return display


def test_closing_reads_no_panel_for_a_display_that_waits(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server_module, "_WAIT_SECONDS", 8.0)
    reads: list[bool] = []

    def read() -> Mapping[str, Any]:
        reads.append(True)
        return {"items": []}

    before = threading.active_count()
    server = DisplayServer([Panel("shopping", "Shopping", "list", read)], 0)
    with waiting_display(server) as display:
        server.close()
        assert display.recv(100) == b""

    wait_for_threads(before)
    assert reads == []


def test_display_that_closes_while_it_waits_is_no_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(server_module, "_WAIT_SECONDS", 8.0)
    server = DisplayServer([Actions().panel()], 0)
    before = threading.active_count()
    try:
        display = waiting_display(server)
        # Closes with a reset, so that writing to it fails.
        display.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        display.close()
        server.refresh()
        wait_for_threads(before)
    finally:
        server.close()

    assert capsys.readouterr().err == ""


def test_unreadable_panel_is_left_out_and_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    def read() -> Mapping[str, Any]:
        raise OSError("disk gone")

    broken = Panel("broken", "Broken", "list", read)

    with serving(broken, Actions().panel()) as client:
        for _ in range(2):
            panels = client.get("/panels").json()["panels"]
            assert [panel["name"] for panel in panels] == ["shopping"]

    assert [(r.levelno, r.getMessage()) for r in caplog.records] == [
        (logging.ERROR, "Could not read panel broken")
    ]


def test_action_gets_validated_arguments() -> None:
    actions = Actions()

    with serving(actions.panel()) as client:
        response = client.post("/panels/shopping/add", json={"text": "milk", "count": "2"})

    assert (response.status_code, response.json()) == (200, {})
    assert actions.received == [AddArgs(text="milk", count=2)]


@pytest.mark.parametrize(
    ("action", "body", "status"),
    [
        ("add", b"{}", 400),
        ("add", b"not json", 400),
        ("refuse", b'{"text": "milk"}', 400),
        ("crash", b'{"text": "milk"}', 500),
    ],
)
def test_failed_action(action: str, body: bytes, status: int) -> None:
    actions = Actions()

    with serving(actions.panel()) as client:
        response = client.post(f"/panels/shopping/{action}", content=body, headers=JSON)

    assert response.status_code == status
    assert response.json()["error"]
    assert actions.received == []


def test_unexpected_error_of_an_action_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with serving(Actions().panel()) as client:
        client.post("/panels/shopping/crash", json={"text": "milk"})

    assert caplog.messages == ["The action /panels/shopping/crash failed"]


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("GET", "/"),
        ("GET", "/panels/shopping"),
        ("POST", "/panels"),
        ("POST", "/panels/todo/add"),
        ("POST", "/panels/shopping/delete"),
        ("POST", "/other/shopping/add"),
    ],
)
def test_unknown_address(method: str, path: str) -> None:
    actions = Actions()

    with serving(actions.panel()) as client:
        response = client.request(method, path, content=b'{"text": "milk"}', headers=JSON)

    assert response.status_code == 404
    assert actions.received == []


def test_too_long_body() -> None:
    actions = Actions()
    body = AddArgs(text="a" * 20_000).model_dump_json().encode()

    with serving(actions.panel()) as client:
        response = client.post("/panels/shopping/add", content=body, headers=JSON)

    assert response.status_code == 400
    assert actions.received == []


@pytest.mark.parametrize(
    ("method", "headers"),
    [
        ("GET", {"Origin": "http://evil.example"}),
        ("POST", {**JSON, "Origin": "http://evil.example"}),
        ("GET", {"Host": "evil.example"}),
        ("POST", {"Content-Type": "text/plain"}),
    ],
)
def test_web_pages_are_refused(method: str, headers: dict[str, str]) -> None:
    actions = Actions()
    path = "/panels" if method == "GET" else "/panels/shopping/add"

    with serving(actions.panel()) as client:
        response = client.request(method, path, content=b'{"text": "milk"}', headers=headers)

    assert response.status_code == 403
    assert actions.received == []


def test_closed_server_refuses_connections() -> None:
    server = DisplayServer([], 0)
    server.close()

    with httpx.Client(trust_env=False) as client, pytest.raises(httpx.ConnectError):
        client.get(f"{server.url}/panels")


def test_conversation_keeps_the_last_messages() -> None:
    conversation = Conversation()
    for number in range(35):
        conversation.add("user", str(number))

    messages = conversation.panel().read()["messages"]

    assert messages == [{"speaker": "user", "text": str(number)} for number in range(5, 35)]


@pytest.mark.parametrize("reply", ["Hi.", ""])
def test_assistant_reports_messages(reply: str) -> None:
    events: list[tuple[str, str]] = []

    class Responder:
        def respond(self, text: str) -> str:
            events.append(("responder", text))
            return reply

    def record(speaker: str, text: str) -> None:
        events.append((speaker, text))

    assert Assistant([Responder()], record).handle("Hello.") == reply

    expected = [("user", "Hello."), ("responder", "Hello.")]
    assert events == expected + ([("assistant", reply)] if reply else [])


def built_app(tmp_path: Path, display: DisplayConfig) -> App:
    config = Config(
        data_dir=tmp_path,
        display=display,
        light=LightConfig(enabled=False),
        llm=LLMConfig(base_url="http://127.0.0.1:1/v1"),
    )
    return build_app(config, announce=lambda text: None, on_slow_tool=lambda: None)


def test_built_app_without_a_display(tmp_path: Path) -> None:
    with built_app(tmp_path, DisplayConfig()) as app:
        assert app.display is None


def test_built_app_serves_the_panels(tmp_path: Path) -> None:
    with built_app(tmp_path, DisplayConfig(mode="serve", port=free_port())) as app:
        assert app.display is not None
        url = f"{app.display.url}/panels"
        reply = app.assistant.handle("what time is it")
        with httpx.Client(trust_env=False) as client:
            panels = client.get(url).json()["panels"]

    assert [panel["name"] for panel in panels] == [
        "clock",
        "timers",
        "shopping",
        "todo",
        "conversation",
    ]
    assert panels[-1]["data"] == {
        "messages": [
            {"speaker": "user", "text": "what time is it"},
            {"speaker": "assistant", "text": reply},
        ]
    }
    with httpx.Client(trust_env=False) as client, pytest.raises(httpx.ConnectError):
        client.get(url)


def test_built_app_when_the_port_is_taken(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        port = taken.getsockname()[1]
        with built_app(tmp_path, DisplayConfig(mode="serve", port=port)) as app:
            assert app.display is None
            assert re.fullmatch(r"It's .+\.", app.assistant.handle("what time is it"))

    (record,) = caplog.records
    assert record.levelno == logging.WARNING
    assert record.getMessage().startswith(f"No display: port {port} cannot be used")
