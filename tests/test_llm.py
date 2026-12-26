import json
from collections.abc import Callable
from datetime import date
from typing import Any

import httpx
import pytest
from pydantic import BaseModel

from openassistant.config import LLMConfig
from openassistant.contracts import Exchange, LLMUnavailableError, Plugin, Tool, ToolError
from openassistant.llm.agent import REMINDER, SYSTEM_PROMPT, UNCONFIRMED, LLMAgent
from openassistant.llm.client import ChatClient
from openassistant.llm.grounding import unsupported
from openassistant.registry import ToolRegistry

SYSTEM = {"role": "system", "content": f"{SYSTEM_PROMPT}\nToday is Friday, December 25, 2026."}
Handler = Callable[[httpx.Request], httpx.Response]


class EchoArgs(BaseModel):
    text: str = "nothing"


def echo(args: EchoArgs) -> str:
    return f"echo {args.text}"


def broken(args: EchoArgs) -> str:
    raise ToolError("The search failed.")


def long_text(args: EchoArgs) -> str:
    return "x" * 5000


def make_registry() -> ToolRegistry:
    registry = ToolRegistry()
    registry.add_plugin(
        Plugin(
            "fake",
            (
                Tool("echo", "Echo", EchoArgs, echo),
                Tool("slow_echo", "Slow echo", EchoArgs, echo, slow=True),
                Tool("source", "Source", EchoArgs, echo, evidence=True),
                Tool("broken", "Broken", EchoArgs, broken),
                Tool("long", "Long", EchoArgs, long_text),
            ),
        )
    )
    return registry


def says(content: str | None) -> dict[str, Any]:
    return {"role": "assistant", "content": content}


def tool_call(call_id: str, name: str, arguments: str = "{}") -> dict[str, Any]:
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": arguments}}


def asks(*calls: dict[str, Any]) -> dict[str, Any]:
    return {"role": "assistant", "content": None, "tool_calls": list(calls)}


def result(call_id: str, content: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": content}


def user(content: str) -> dict[str, Any]:
    return {"role": "user", "content": content}


def asked(content: str) -> dict[str, Any]:
    """The current request, as the agent sends it."""
    return user(content + REMINDER)


def ok(message: Any) -> httpx.Response:
    return httpx.Response(200, json={"choices": [{"message": message}]})


class Server:
    """Replies with the queued messages or responses and records the request bodies."""

    def __init__(self, *replies: dict[str, Any] | httpx.Response) -> None:
        self.replies = list(replies)
        self.requests: list[dict[str, Any]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(json.loads(request.content))
        reply = self.replies.pop(0)
        return reply if isinstance(reply, httpx.Response) else ok(reply)


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def make_client(handler: Handler, config: LLMConfig | None = None) -> ChatClient:
    return ChatClient(config or LLMConfig(), httpx.MockTransport(handler))


def make_agent(
    handler: Handler,
    *,
    on_slow_tool: Callable[[], None] = lambda: None,
    clock: Callable[[], float] = lambda: 0.0,
) -> LLMAgent:
    return LLMAgent(
        make_client(handler),
        make_registry(),
        on_slow_tool=on_slow_tool,
        clock=clock,
        today=lambda: date(2026, 12, 25),
    )


@pytest.mark.parametrize("base_url", ["http://host:1/v1", "http://host:1/v1/"])
def test_client_request(base_url: str) -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return ok(says("hi"))

    config = LLMConfig(base_url=base_url, model="m", temperature=0.5, max_tokens=7)
    client = make_client(handler, config)
    tools = [{"type": "function"}]
    assert client.complete([user("a")], []) == says("hi")
    client.complete([user("a")], tools)
    client.complete([user("a")], tools, tool_choice="none")
    client.close()

    plain = {"model": "m", "messages": [user("a")], "temperature": 0.5, "max_tokens": 7}
    assert [str(request.url) for request in seen] == ["http://host:1/v1/chat/completions"] * 3
    assert [request.method for request in seen] == ["POST"] * 3
    assert [json.loads(request.content) for request in seen] == [
        plain,
        {**plain, "tools": tools, "tool_choice": "auto"},
        {**plain, "tools": tools, "tool_choice": "none"},
    ]


def test_client_ignores_the_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    options: list[dict[str, Any]] = []

    class RecordingClient(httpx.Client):
        def __init__(self, **kwargs: Any) -> None:
            options.append(kwargs)
            super().__init__(**kwargs)

    monkeypatch.setattr(httpx, "Client", RecordingClient)
    ChatClient(LLMConfig()).close()
    assert [kwargs["trust_env"] for kwargs in options] == [False]


def refuse(request: httpx.Request) -> httpx.Response:
    raise httpx.ConnectError("refused", request=request)


@pytest.mark.parametrize(
    "handler",
    [
        refuse,
        lambda request: httpx.Response(500, json={"choices": [{"message": says("no")}]}),
        lambda request: httpx.Response(200, text="not json"),
        lambda request: httpx.Response(200, json=[]),
        lambda request: httpx.Response(200, json={}),
        lambda request: httpx.Response(200, json={"choices": []}),
        lambda request: httpx.Response(200, json={"choices": [{}]}),
        lambda request: ok("text"),
        lambda request: ok({"content": 3}),
        lambda request: ok({"tool_calls": "echo"}),
        lambda request: ok(asks({"id": "1"})),
        lambda request: ok(asks({"function": {"name": "echo", "arguments": ""}})),
        lambda request: ok(asks({"id": "1", "function": {"name": "echo", "arguments": {}}})),
    ],
)
def test_unusable_server(handler: Handler) -> None:
    with pytest.raises(LLMUnavailableError):
        make_agent(handler).respond("hello")


def test_direct_answer() -> None:
    server = Server(says("**Hello** there."))
    assert make_agent(server).respond("hi") == "Hello there."
    assert server.requests[0]["messages"] == [SYSTEM, asked("hi")]
    assert server.requests[0]["tools"] == make_registry().schemas()
    assert server.requests[0]["tool_choice"] == "auto"


@pytest.mark.parametrize("content", [None, "", "<think>hmm</think>"])
def test_empty_answer(content: str | None) -> None:
    agent = make_agent(Server(says(content)))
    assert agent.respond("hi") == "Sorry, I don't have an answer for that."


def test_one_tool_call() -> None:
    request = asks(tool_call("c1", "echo", '{"text": "a"}'))
    server = Server(request, says("Done."))
    assert make_agent(server).respond("go") == "Done."
    assert [body["messages"] for body in server.requests] == [
        [SYSTEM, asked("go")],
        [SYSTEM, asked("go"), request, result("c1", "echo a")],
    ]


def test_two_calls_in_one_reply() -> None:
    request = asks(tool_call("c1", "echo", ""), tool_call("c2", "echo", '{"text": "b"}'))
    server = Server(request, says("Done."))
    make_agent(server).respond("go")
    assert server.requests[1]["messages"][2:] == [
        request,
        result("c1", "echo nothing"),
        result("c2", "echo b"),
    ]


@pytest.mark.parametrize("arguments", ["{", "[1]", '"text"', "null", " "])
def test_invalid_arguments(arguments: str) -> None:
    slow: list[str] = []
    server = Server(asks(tool_call("c1", "slow_echo", arguments)), says("Done."))
    make_agent(server, on_slow_tool=lambda: slow.append("x")).respond("go")
    assert server.requests[1]["messages"][-1] == result(
        "c1", "Error: the arguments were not valid JSON."
    )
    assert slow == []


def test_tool_error() -> None:
    server = Server(asks(tool_call("c1", "broken")), says("It failed."))
    assert make_agent(server).respond("go") == "It failed."
    assert server.requests[1]["messages"][-1] == result("c1", "Error: The search failed.")


def test_tool_content_is_cut() -> None:
    server = Server(asks(tool_call("c1", "long")), says("Done."))
    make_agent(server).respond("go")
    assert server.requests[1]["messages"][-1]["content"] == "x" * 4000


def test_round_limit() -> None:
    rounds = [asks(tool_call(f"c{index}", "echo")) for index in range(5)]
    server = Server(*rounds)
    assert make_agent(server).respond("go") == "Sorry, I don't have an answer for that."
    assert [body["tool_choice"] for body in server.requests] == ["auto"] * 4 + ["none"]
    sent = server.requests[-1]["messages"]
    assert [message["role"] for message in sent[2:]] == ["assistant", "tool"] * 4


def test_slow_tool_is_announced_once_per_request() -> None:
    events: list[str] = []
    server = Server(
        asks(tool_call("c1", "echo")),
        asks(tool_call("c2", "slow_echo")),
        asks(tool_call("c3", "slow_echo")),
        says("Done."),
        asks(tool_call("c4", "slow_echo")),
        says("Done."),
    )

    def handler(request: httpx.Request) -> httpx.Response:
        events.append("request")
        return server(request)

    agent = make_agent(handler, on_slow_tool=lambda: events.append("slow"))
    agent.respond("go")
    assert events == ["request", "request", "slow", "request", "request"]
    events.clear()
    agent.respond("again")
    assert events == ["request", "slow", "request"]


def test_history_keeps_tool_messages_and_is_capped() -> None:
    request = asks(tool_call("c1", "echo"))
    server = Server(request, *[says(f"*a{index}*") for index in range(6)])
    agent = make_agent(server)
    for index in range(6):
        agent.respond(f"q{index}")
    assert server.requests[2]["messages"] == [
        SYSTEM,
        user("q0"),
        request,
        result("c1", "echo nothing"),
        says("a0"),
        asked("q1"),
    ]
    expected = [SYSTEM]
    for index in range(1, 5):
        expected += [user(f"q{index}"), says(f"a{index}")]
    assert server.requests[-1]["messages"] == [*expected, asked("q5")]


def test_tool_content_is_cut_further_in_the_history() -> None:
    server = Server(asks(tool_call("c1", "long")), says("Done."), says("Again."))
    agent = make_agent(server)
    agent.respond("go")
    agent.respond("more")
    assert server.requests[1]["messages"][-1] == result("c1", "x" * 4000)
    assert server.requests[2]["messages"][3] == result("c1", "x" * 500)


def test_history_expires_after_the_last_reply() -> None:
    clock = Clock()
    server = Server(says("a0"), says("a1"), says("a2"))
    agent = make_agent(server, clock=clock)
    agent.respond("q0")
    clock.now += 300.0
    agent.respond("q1")
    assert len(server.requests[1]["messages"]) == 4
    clock.now += 300.1
    agent.respond("q2")
    assert server.requests[2]["messages"] == [SYSTEM, asked("q2")]


def test_failed_request_adds_nothing_to_history() -> None:
    server = Server(says("a0"), asks(tool_call("c1", "echo")), httpx.Response(500), says("a2"))
    agent = make_agent(server)
    agent.respond("q0")
    with pytest.raises(LLMUnavailableError):
        agent.respond("q1")
    agent.respond("q2")
    assert server.requests[-1]["messages"] == [SYSTEM, user("q0"), says("a0"), asked("q2")]


TOKYO = Exchange("Time in Tokyo?", "get_time_in_place", {"timezone": "Asia/Tokyo"}, "It's 3 AM.")


def test_exchange_of_another_tier_is_remembered() -> None:
    server = Server(says("a0"))
    agent = make_agent(server)
    agent.remember(TOKYO)
    agent.remember(TOKYO)
    agent.respond("And in London?")
    first, second = (
        [
            user("Time in Tokyo?"),
            asks(tool_call(f"earlier_{number}", "get_time_in_place", '{"timezone": "Asia/Tokyo"}')),
            result(f"earlier_{number}", "It's 3 AM."),
            says("It's 3 AM."),
        ]
        for number in (1, 2)
    )
    assert server.requests[0]["messages"] == [SYSTEM, *first, *second, asked("And in London?")]


def test_remembered_exchanges_expire() -> None:
    clock = Clock()
    server = Server(says("a0"), says("a1"))
    agent = make_agent(server, clock=clock)
    agent.respond("q0")
    clock.now += 300.1
    agent.remember(TOKYO)
    clock.now += 300.0
    agent.respond("q1")
    assert len(server.requests[1]["messages"]) == 6
    assert server.requests[1]["messages"][1] == user("Time in Tokyo?")


@pytest.mark.parametrize(
    ("tool", "answer", "confirmed"),
    [
        ("source", "Meloni is 49.", True),
        ("source", "It was Mario Draghi.", False),
        ("source", "She is 47.", False),
        ("source", "I could not find it.", True),
        ("echo", "It was Mario Draghi.", True),
    ],
)
def test_answer_that_the_results_do_not_contain(tool: str, answer: str, confirmed: bool) -> None:
    arguments = '{"text": "Giorgia Meloni, 49"}'
    server = Server(asks(tool_call("c1", tool, arguments)), says(answer), says("Bye."))
    agent = make_agent(server)
    expected = answer if confirmed else f"{UNCONFIRMED} {answer}"
    assert agent.respond("Who?") == expected
    agent.respond("Bye")
    assert server.requests[2]["messages"][4] == says(expected)


def test_answer_after_a_failed_search_is_unconfirmed() -> None:
    broken_source = Tool("source", "Source", EchoArgs, broken, evidence=True)
    registry = ToolRegistry()
    registry.add_plugin(Plugin("fake", (broken_source,)))
    server = Server(asks(tool_call("c1", "source")), says("The capital is Canberra."))
    agent = LLMAgent(make_client(server), registry)
    assert agent.respond("Capital?") == f"{UNCONFIRMED} The capital is Canberra."


@pytest.mark.parametrize(
    ("answer", "sources", "missing"),
    [
        ("The Tower's height is 8,848.86 m.", "tower: 8848.86 metres", []),
        ("François Hollande led France.", "Francois HOLLANDE, France", []),
        ("Before Macron it was George VI, in 1936.", "Macron", ["George", "VI", "1936"]),
        ("However, they won 4-2.", "4 to 2", []),
        ("I couldn't find it. Please try again later.", "", []),
    ],
)
def test_unsupported(answer: str, sources: str, missing: list[str]) -> None:
    assert unsupported(answer, sources) == missing
