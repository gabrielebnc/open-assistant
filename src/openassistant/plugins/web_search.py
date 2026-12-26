"""Web search through a SearXNG instance, when configured, and through `ddgs`."""

import logging
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import httpx
from ddgs import DDGS
from ddgs.exceptions import DDGSException
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from openassistant.contracts import Plugin, PluginContext, Tool, ToolError

logger = logging.getLogger(__name__)

SNIPPET_LIMIT = 500
DDGS_ATTEMPTS = 2


class WebSearchSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    searxng_url: str = ""
    max_results: int = Field(default=3, ge=1, le=10)
    timeout_seconds: float = 5.0


class WebSearchArgs(BaseModel):
    query: str = Field(min_length=1)


@dataclass(frozen=True, slots=True)
class SearchResult:
    title: str
    snippet: str


class SearchFailed(Exception):
    """A backend failed or found nothing. The message never contains the query."""


Backend = Callable[[str], list[SearchResult]]


class _SearxngEntry(BaseModel):
    title: str
    # SearXNG has no content for some results.
    content: str | None = None


class _SearxngReply(BaseModel):
    results: list[_SearxngEntry]


def _searxng_backend(client: httpx.Client, settings: WebSearchSettings) -> Backend:
    url = f"{settings.searxng_url.rstrip('/')}/search"

    def search(query: str) -> list[SearchResult]:
        # The messages of these errors can contain the URL, and so the query.
        try:
            response = client.get(url, params={"q": query, "format": "json"})
            response.raise_for_status()
            reply = _SearxngReply.model_validate_json(response.content)
        except (httpx.HTTPError, httpx.InvalidURL, ValidationError) as error:
            raise SearchFailed(f"SearXNG: {type(error).__name__}") from error
        if not reply.results:
            raise SearchFailed("SearXNG: no results")
        return [
            SearchResult(entry.title, entry.content or "")
            for entry in reply.results[: settings.max_results]
        ]

    return search


def _ddgs_backend(settings: WebSearchSettings) -> Backend:
    timeout = math.ceil(settings.timeout_seconds)

    def search(query: str) -> list[SearchResult]:
        reason = "no results"
        for _ in range(DDGS_ATTEMPTS):
            try:
                entries = DDGS(timeout=timeout).text(query, max_results=settings.max_results)
            except DDGSException as error:
                reason = type(error).__name__
                continue
            if entries:
                return [SearchResult(entry["title"], entry["body"]) for entry in entries]
        raise SearchFailed(f"ddgs: {reason}")

    return search


def _format(results: Sequence[SearchResult]) -> str:
    lines = []
    for number, result in enumerate(results, start=1):
        title = " ".join(result.title.split())
        snippet = " ".join(result.snippet.split())[:SNIPPET_LIMIT]
        lines.append(f"{number}. {title}: {snippet}")
    return "\n".join(lines)


def create_plugin(
    context: PluginContext, *, transport: httpx.BaseTransport | None = None
) -> Plugin:
    """Build the plugin. `transport` replaces the network for SearXNG in tests."""
    settings = WebSearchSettings.model_validate(dict(context.settings))
    client = httpx.Client(timeout=settings.timeout_seconds, transport=transport)
    backends = [_ddgs_backend(settings)]
    if settings.searxng_url:
        backends.insert(0, _searxng_backend(client, settings))

    def web_search(args: WebSearchArgs) -> str:
        for backend in backends:
            try:
                return _format(backend(args.query))
            except SearchFailed as error:
                logger.warning("Search backend failed: %s", error)
        raise ToolError("Web search is unavailable right now.")

    tool = Tool(
        name="web_search",
        description=(
            "Search the web. Use for weather, news, sports, prices, people, places, events "
            "and any other factual question."
        ),
        args_model=WebSearchArgs,
        handler=web_search,
        slow=True,
        evidence=True,
    )
    return Plugin("web_search", (tool,), close=client.close)
