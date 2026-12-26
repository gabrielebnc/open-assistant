import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import pytest
from ddgs.exceptions import DDGSException
from pydantic import ValidationError

import openassistant.plugins.web_search
from openassistant.contracts import Plugin, PluginContext, ToolError
from openassistant.plugins.web_search import create_plugin
from openassistant.registry import ToolRegistry

SEARXNG = {"searxng_url": "http://searx.test/"}
QUERY = "private question"
UNAVAILABLE = r"^Web search is unavailable right now\.$"

Reply = list[dict[str, str]] | Exception


class FakeDDGS:
    """Stands in for the DDGS class; each search takes the next reply."""

    def __init__(self, *replies: Reply) -> None:
        self.replies = list(replies)
        self.timeouts: list[int] = []
        self.searches: list[tuple[str, int]] = []

    def __call__(self, *, timeout: int) -> "FakeDDGS":
        self.timeouts.append(timeout)
        return self

    def text(self, query: str, *, max_results: int) -> list[dict[str, str]]:
        self.searches.append((query, max_results))
        reply = self.replies.pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


def fake_ddgs(monkeypatch: pytest.MonkeyPatch, *replies: Reply) -> FakeDDGS:
    fake = FakeDDGS(*replies)
    monkeypatch.setattr(openassistant.plugins.web_search, "DDGS", fake)
    return fake


def hit(title: str, body: str) -> dict[str, str]:
    return {"title": title, "href": "http://example.test/page", "body": body}


def searxng(
    handler: Callable[[httpx.Request], httpx.Response], requests: list[httpx.Request]
) -> httpx.MockTransport:
    def record(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return handler(request)

    return httpx.MockTransport(record)


def make_plugin(
    settings: dict[str, Any], transport: httpx.BaseTransport | None = None
) -> tuple[ToolRegistry, Plugin]:
    context = PluginContext(announce=lambda text: None, data_dir=Path(), settings=settings)
    plugin = create_plugin(context, transport=transport)
    registry = ToolRegistry()
    registry.add_plugin(plugin)
    return registry, plugin


def search(registry: ToolRegistry) -> str:
    return registry.call("web_search", {"query": QUERY})


def test_tool_declaration() -> None:
    _, plugin = make_plugin({})
    (tool,) = plugin.tools
    assert tool.name == "web_search"
    assert tool.slow
    assert tool.evidence
    assert tool.description == (
        "Search the web. Use for weather, news, sports, prices, people, places, events "
        "and any other factual question."
    )
    assert plugin.intents == ()


def test_searxng_is_tried_first(monkeypatch: pytest.MonkeyPatch) -> None:
    ddgs = fake_ddgs(monkeypatch)
    requests: list[httpx.Request] = []
    results = [{"title": f"T{n}", "content": f"C{n}", "url": "http://x.test"} for n in range(5)]
    transport = searxng(lambda request: httpx.Response(200, json={"results": results}), requests)
    registry, _ = make_plugin({**SEARXNG, "max_results": 2}, transport)

    assert search(registry) == "1. T0: C0\n2. T1: C1"
    (request,) = requests
    assert request.method == "GET"
    assert str(request.url.copy_with(query=None)) == "http://searx.test/search"
    assert dict(request.url.params) == {"q": QUERY, "format": "json"}
    assert ddgs.searches == []


@pytest.mark.parametrize("content", [{}, {"content": None}])
def test_searxng_result_without_content(content: dict[str, None]) -> None:
    reply = {"results": [{"title": "T", **content}]}
    transport = searxng(lambda request: httpx.Response(200, json=reply), [])
    registry, _ = make_plugin(SEARXNG, transport)
    assert search(registry) == "1. T: "


def refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError(f"cannot reach {request.url}", request=request)


@pytest.mark.parametrize(
    "handler",
    [
        refuse,
        lambda request: httpx.Response(500),
        lambda request: httpx.Response(200, text="<html>"),
        lambda request: httpx.Response(200, json=[]),
        lambda request: httpx.Response(200, json={"results": [{"content": "no title"}]}),
        lambda request: httpx.Response(200, json={"results": []}),
    ],
    ids=["connection", "status", "not json", "not an object", "bad entry", "empty"],
)
def test_falls_back_to_ddgs(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    handler: Callable[[httpx.Request], httpx.Response],
) -> None:
    ddgs = fake_ddgs(monkeypatch, [hit("T", "B")])
    requests: list[httpx.Request] = []
    registry, _ = make_plugin(SEARXNG, searxng(handler, requests))
    with caplog.at_level(logging.WARNING, logger="openassistant"):
        assert search(registry) == "1. T: B"
    assert len(requests) == 1
    assert ddgs.searches == [(QUERY, 3)]
    (record,) = [r for r in caplog.records if r.name.startswith("openassistant")]
    assert record.levelno == logging.WARNING
    assert "SearXNG" in record.getMessage()
    assert "private" not in record.getMessage()
    assert record.exc_info is None


def test_searxng_is_not_contacted_when_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    ddgs = fake_ddgs(monkeypatch, [hit("T", "B")])
    requests: list[httpx.Request] = []
    transport = searxng(lambda request: httpx.Response(500), requests)
    registry, _ = make_plugin({"timeout_seconds": 2.5}, transport)
    assert search(registry) == "1. T: B"
    assert requests == []
    assert ddgs.timeouts == [3]


@pytest.mark.parametrize("first", [DDGSException("No results found."), []], ids=["error", "empty"])
def test_second_ddgs_try_succeeds(monkeypatch: pytest.MonkeyPatch, first: Reply) -> None:
    ddgs = fake_ddgs(monkeypatch, first, [hit("T", "B")])
    registry, _ = make_plugin({})
    assert search(registry) == "1. T: B"
    assert len(ddgs.searches) == 2


def test_everything_fails(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    error = DDGSException(f"timed out on {QUERY}")
    ddgs = fake_ddgs(monkeypatch, error, error)
    registry, _ = make_plugin(SEARXNG, searxng(refuse, []))
    caplog.set_level(logging.WARNING, logger="openassistant")
    with pytest.raises(ToolError, match=UNAVAILABLE):
        search(registry)
    assert len(ddgs.searches) == 2
    records = [r for r in caplog.records if r.name.startswith("openassistant")]
    assert [r.levelno for r in records] == [logging.WARNING, logging.WARNING]
    assert all("private" not in r.getMessage() and r.exc_info is None for r in records)


def test_formatting_and_cutting(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_ddgs(monkeypatch, [hit("  A\n title ", "one\t\ttwo\n\nthree "), hit("B", "x" * 600)])
    registry, _ = make_plugin({})
    assert search(registry) == f"1. A title: one two three\n2. B: {'x' * 500}"


def test_empty_query_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    ddgs = fake_ddgs(monkeypatch)
    registry, _ = make_plugin({})
    with pytest.raises(ToolError, match="Invalid arguments"):
        registry.call("web_search", {"query": ""})
    assert ddgs.searches == []


@pytest.mark.parametrize("settings", [{"api_key": "x"}, {"max_results": 0}, {"max_results": 11}])
def test_bad_settings_are_rejected(settings: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        make_plugin(settings)
