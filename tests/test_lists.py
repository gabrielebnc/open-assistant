import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pytest

from openassistant.contracts import Exchange, Panel, ToolError
from openassistant.intents import IntentRouter
from openassistant.plugins import lists
from openassistant.registry import ToolRegistry

SHOPPING = "shopping"
TODO = "todo"

ADD = "add_to_list"
READ = "read_list"
TICK = "tick_off_list"

PHRASES: list[tuple[str, str, dict[str, Any]]] = [
    (
        "Add milk, eggs, and bread to the shopping list.",
        ADD,
        {"list_name": SHOPPING, "items": ["milk", "eggs", "bread"]},
    ),
    (
        "add mac and cheese and salt to my grocery list",
        ADD,
        {"list_name": SHOPPING, "items": ["mac and cheese", "salt"]},
    ),
    (
        "Could you add Call Mom and Dad, then Bob to my to-do list?",
        ADD,
        {"list_name": TODO, "items": ["Call Mom and Dad, then Bob"]},
    ),
    ("Add to my shopping list: apples", ADD, {"list_name": SHOPPING, "items": ["apples"]}),
    (
        "Add a task to call the plumber to my to-do list",
        ADD,
        {"list_name": TODO, "items": ["call the plumber"]},
    ),
    ("What's on my shopping list?", READ, {"list_name": SHOPPING}),
    ("What do I need to buy?", READ, {"list_name": SHOPPING}),
    ("Cross off milk from the shopping list", TICK, {"list_name": SHOPPING, "items": ["milk"]}),
    ("Remove milk from the shopping list", TICK, {"list_name": SHOPPING, "items": ["milk"]}),
    (
        "Mark apples as bought on the shopping list",
        TICK,
        {"list_name": SHOPPING, "items": ["apples"]},
    ),
]

REFUSED = [
    "Don't add milk to the shopping list",
    "Don't remove eggs from the shopping list",
    "Never tick eggs off the shopping list",
    "I already removed eggs from the shopping list",
    "Tick eggs off the shopping list if you like",
    "Don't clear my to-do list",
    "Add it to my to-do list",
    "add milk to the list",
    "Add milk to the shopping list and call John to the to-do list",
    "add milk to the shopping list and set a timer for 5 minutes",
    "What did I put on the shopping list yesterday",
]

WHOLE_LIST = [
    "Clear the shopping list",
    "Delete my to-do list",
    "Remove everything except milk from the shopping list",
]


class Harness:
    def __init__(self, path: Path) -> None:
        self.store = lists.ListStore(path)
        self.plugin = lists.build_plugin(self.store)
        self.registry = ToolRegistry()
        self.registry.add_plugin(self.plugin)
        self.answers: list[Exchange] = []
        self.router = IntentRouter(self.registry, self.answers.append)

    def say(self, text: str) -> str | None:
        return self.router.respond(text)

    def call(self, tool: str, list_name: str, *items: str) -> str:
        arguments: dict[str, Any] = {"list_name": list_name}
        if items:
            arguments["items"] = list(items)
        return self.registry.call(tool, arguments)

    def texts(self, name: str, done: bool = False) -> list[str]:
        return [text for _, text, ticked in self.store.items(name) if ticked == done]

    def panel(self, name: str) -> Panel:
        [panel] = [panel for panel in self.plugin.panels if panel.name == name]
        return panel

    def act(self, name: str, action: str, arguments: Mapping[str, Any]) -> None:
        entry = self.panel(name).actions[action]
        entry.handler(entry.args_model.model_validate(dict(arguments)))


@pytest.fixture
def harness(tmp_path: Path) -> Harness:
    return Harness(tmp_path / "lists.db")


@pytest.mark.parametrize(("phrase", "tool", "arguments"), PHRASES)
def test_phrases(harness: Harness, phrase: str, tool: str, arguments: dict[str, Any]) -> None:
    harness.store.add(SHOPPING, ["milk", "apples"])
    assert harness.say(phrase) is not None
    [answer] = harness.answers
    assert (answer.tool, dict(answer.arguments)) == (tool, arguments)


@pytest.mark.parametrize("phrase", REFUSED)
def test_refused_phrases(harness: Harness, phrase: str) -> None:
    assert harness.say(phrase) is None


def test_nothing_said_deletes_an_item(harness: Harness) -> None:
    harness.store.add(SHOPPING, ["milk", "eggs", "apples"])
    harness.store.add(TODO, ["call John"])
    before = {name: {key for key, _, _ in harness.store.items(name)} for name in (SHOPPING, TODO)}

    def assert_kept() -> None:
        for name, keys in before.items():
            assert keys <= {key for key, _, _ in harness.store.items(name)}

    for phrase in [phrase for phrase, _, _ in PHRASES] + REFUSED + WHOLE_LIST:
        harness.say(phrase)
        assert_kept()
    arguments: dict[str, dict[str, Any]] = {
        ADD: {"list_name": SHOPPING, "items": ["rice"]},
        READ: {"list_name": SHOPPING},
        TICK: {"list_name": TODO, "items": ["call John"]},
        "delete_from_list": {},
    }
    assert set(arguments) == {tool.name for tool in harness.plugin.tools}
    harness.store.add(TODO, ["call John"])
    for name, values in arguments.items():
        harness.registry.call(name, values)
        assert_kept()
    assert harness.plugin.examples == ()


@pytest.mark.parametrize("phrase", [WHOLE_LIST[0], WHOLE_LIST[2]])
def test_whole_list_requests_tick_nothing(harness: Harness, phrase: str) -> None:
    harness.store.add(SHOPPING, ["milk", "eggs"])
    assert harness.say(phrase) is not None
    assert harness.texts(SHOPPING) == ["milk", "eggs"]
    assert harness.texts(SHOPPING, done=True) == []


def test_a_second_store_sees_the_items(harness: Harness, tmp_path: Path) -> None:
    harness.call(ADD, SHOPPING, "milk")
    other = lists.ListStore(tmp_path / "lists.db")
    assert [text for _, text, _ in other.items(SHOPPING)] == ["milk"]


def test_adding_again(harness: Harness) -> None:
    assert harness.call(ADD, SHOPPING, "milk") == "Added milk to the shopping list."
    assert harness.call(ADD, SHOPPING, "Milk") == "Milk is already on the shopping list."
    assert harness.texts(SHOPPING) == ["milk"]
    harness.call(TICK, SHOPPING, "milk")
    assert harness.call(ADD, SHOPPING, "milk") == "Added milk to the shopping list."
    assert harness.texts(SHOPPING) == ["milk"]
    assert harness.texts(SHOPPING, done=True) == []


@pytest.mark.parametrize(("wanted", "ticked"), [("oat milk", "oat milk"), ("milk", "oat milk")])
def test_ticking(harness: Harness, wanted: str, ticked: str) -> None:
    harness.store.add(SHOPPING, ["oat milk", "eggs"])
    assert harness.call(TICK, SHOPPING, wanted) == f"Ticked {ticked} off the shopping list."
    assert harness.texts(SHOPPING, done=True) == [ticked]


def test_ticking_by_exact_text_wins_over_a_part(harness: Harness) -> None:
    harness.store.add(SHOPPING, ["oat milk", "milk"])
    harness.call(TICK, SHOPPING, "milk")
    assert harness.texts(SHOPPING, done=True) == ["milk"]


def test_ticking_asks_when_two_fit(harness: Harness) -> None:
    harness.store.add(SHOPPING, ["oat milk", "soy milk"])
    with pytest.raises(ToolError, match="Which one do you mean: oat milk or soy milk"):
        harness.call(TICK, SHOPPING, "milk")
    assert harness.texts(SHOPPING, done=True) == []


def test_ticking_an_unknown_item(harness: Harness) -> None:
    with pytest.raises(ToolError, match="I can't find bread on the shopping list."):
        harness.call(TICK, SHOPPING, "bread")


def test_reading_a_long_list(harness: Harness) -> None:
    harness.store.add(SHOPPING, [f"item {number}" for number in range(12)])
    reply = harness.call(READ, SHOPPING)
    assert reply.endswith("item 9 and 2 more.")


def test_reading_an_empty_list(harness: Harness) -> None:
    assert harness.call(READ, SHOPPING) == "There is nothing left on the shopping list."


def test_panel_actions(harness: Harness) -> None:
    harness.act(SHOPPING, "add", {"text": " milk "})
    harness.act(SHOPPING, "add", {"text": "eggs"})
    harness.act(TODO, "add", {"text": "call John"})
    [milk, eggs] = [key for key, _, _ in harness.store.items(SHOPPING)]
    [(task, _, _)] = harness.store.items(TODO)

    harness.act(SHOPPING, "set_done", {"id": milk, "done": True})
    assert harness.panel(SHOPPING).read()["items"] == [
        {"id": eggs, "text": "eggs", "done": False},
        {"id": milk, "text": "milk", "done": True},
    ]
    harness.act(SHOPPING, "set_done", {"id": milk, "done": False})
    assert harness.texts(SHOPPING) == ["milk", "eggs"]

    harness.act(SHOPPING, "set_done", {"id": milk, "done": True})
    harness.act(TODO, "set_done", {"id": task, "done": True})
    harness.act(SHOPPING, "remove_done", {"ids": [milk, eggs, task]})
    assert [key for key, _, _ in harness.store.items(SHOPPING)] == [eggs]
    assert [key for key, _, _ in harness.store.items(TODO)] == [task]


def test_adding_from_several_threads(harness: Harness) -> None:
    def add(worker: int) -> None:
        for number in range(25):
            harness.store.add(SHOPPING, [f"item {worker} {number}"])

    threads = [threading.Thread(target=add, args=(worker,)) for worker in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert len(harness.store.items(SHOPPING)) == 100
