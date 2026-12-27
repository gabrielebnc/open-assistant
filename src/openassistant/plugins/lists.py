"""The shopping list and the to-do list, kept in a small database.

Nothing said to the assistant deletes an item. Items are ticked off, which can be undone, and only
the user can delete ticked items, in a display. The lists have no `Examples`, so the light tier,
which guesses what a request means, never changes them.
"""

import re
import sqlite3
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing, contextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import BaseModel, Field, StringConstraints

from openassistant.contracts import (
    Intent,
    Panel,
    PanelAction,
    Plugin,
    PluginContext,
    Tool,
    ToolError,
)

ListName = Literal["shopping", "todo"]
Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=200)]

_SPOKEN: dict[str, str] = {"shopping": "shopping list", "todo": "to-do list"}
_TITLES: dict[str, str] = {"shopping": "Shopping", "todo": "To-do"}
_MAX_SPOKEN_ITEMS = 10
_NO_DELETING = (
    "I don't delete from your lists. I can tick items off, "
    "and you can remove ticked items in the display window."
)
_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    list TEXT NOT NULL,
    text TEXT NOT NULL,
    done INTEGER NOT NULL DEFAULT 0
)
"""


class ItemsArgs(BaseModel):
    list_name: ListName = Field(description="shopping for things to buy, todo for tasks")
    items: list[Text] = Field(min_length=1, max_length=30, description="One entry per item")


class ReadListArgs(BaseModel):
    list_name: ListName = Field(description="shopping for things to buy, todo for tasks")


class NoArgs(BaseModel):
    pass


class AddItem(BaseModel):
    text: Text


class SetDone(BaseModel):
    id: int
    done: bool


class RemoveDone(BaseModel):
    ids: list[int] = Field(max_length=1000)


def _key(text: str) -> str:
    """Reduce an item to the form in which two items are compared."""
    words = " ".join(re.findall(r"[\w']+", text.casefold()))
    return re.sub(r"^(?:the|my|some|an?) (?=.)", "", words)


def _join(items: Sequence[str]) -> str:
    """Put items in one spoken phrase, as in "milk, eggs and bread"."""
    return " and ".join(filter(None, (", ".join(items[:-1]), items[-1])))


class ListStore:
    """The items of every list. Safe to use from any thread and from several processes."""

    def __init__(self, path: Path) -> None:
        self._path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self._open() as database:
            database.execute(_SCHEMA)

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        """One transaction in a connection of its own. It takes the write lock at once."""
        with closing(sqlite3.connect(self._path, timeout=5, isolation_level=None)) as database:
            database.execute("BEGIN IMMEDIATE")
            with database:
                yield database

    def items(self, name: str) -> list[tuple[int, str, bool]]:
        """The id, the text and whether it is ticked, with open items first."""
        with self._open() as database:
            return self._items(database, name)

    def _items(self, database: sqlite3.Connection, name: str) -> list[tuple[int, str, bool]]:
        rows = database.execute(
            "SELECT id, text, done FROM items WHERE list = ? ORDER BY done, id", (name,)
        )
        return [(key, text, bool(done)) for key, text, done in rows]

    def add(self, name: str, texts: Sequence[str]) -> list[str]:
        """Add items, or untick them if they are there. Return those that were not open yet."""
        added = []
        with self._open() as database:
            known = {_key(text): (key, done) for key, text, done in self._items(database, name)}
            for text in texts:
                key, done = known.get(_key(text), (None, False))
                if key is None:
                    cursor = database.execute(
                        "INSERT INTO items (list, text) VALUES (?, ?)", (name, text)
                    )
                    key = cursor.lastrowid or 0
                elif done:
                    database.execute("UPDATE items SET done = 0 WHERE id = ?", (key,))
                else:
                    continue
                known[_key(text)] = (key, False)
                added.append(text)
        return added

    def tick(self, name: str, wanted: str) -> list[str]:
        """Tick the open item with this text, else the only one that holds all its words.

        Return the items that fit. Only a single one is ticked.
        """
        words = set(_key(wanted).split())
        with self._open() as database:
            open_items = [item for item in self._items(database, name) if not item[2]]
            found = [item for item in open_items if _key(item[1]) == _key(wanted)]
            if not found and words:
                found = [item for item in open_items if words <= set(_key(item[1]).split())]
            if len(found) == 1:
                database.execute("UPDATE items SET done = 1 WHERE id = ?", (found[0][0],))
        return [text for _, text, _ in found]

    def set_done(self, name: str, key: int, done: bool) -> None:
        with self._open() as database:
            database.execute(
                "UPDATE items SET done = ? WHERE id = ? AND list = ?", (done, key, name)
            )

    def remove_done(self, name: str, keys: Sequence[int]) -> None:
        """Delete these items for good. An item that is not ticked stays."""
        with self._open() as database:
            database.executemany(
                "DELETE FROM items WHERE id = ? AND list = ? AND done = 1",
                [(key, name) for key in keys],
            )


_SHOPPING = r"(?:shopping|grocery|groceries) list"
_TODO = r"(?:to[ -]?do|task)s? list|to[ -]?dos|tasks"
_LIST = rf"(?:the |my |our )?(?:(?P<shopping>{_SHOPPING})|(?P<todo>{_TODO}))"
_ITEMS = r"(?P<items>.+?)"
_ADD_PHRASES = (
    rf"(?:add|put) (?:a (?:task|reminder|note) to )?{_ITEMS} (?:to|on|onto|in) {_LIST}",
    rf"add to {_LIST}[:,]? {_ITEMS}",
)
_READ_PHRASES = (
    rf"what(?:'s| is)(?: left| still)? (?:on|in) {_LIST}",
    rf"(?:read|show|tell|give)(?: me| out)? {_LIST}",
    r"what do (?:i|we) (?:need|have) to (?:(?P<shopping>buy)|(?P<todo>do))",
)
_DELETE_PHRASES = (
    rf"(?:clear|empty|delete|erase|wipe|reset|remove)(?: out)? {_LIST}",
    r"(?:clear|delete|erase|wipe|remove|take|tick|check|cross) (?:everything|all(?: .+)?)"
    rf" (?:from|on|in|off)(?: of)? {_LIST}",
)
_TICK_PHRASES = (
    rf"(?:check|cross|tick) off {_ITEMS} (?:from|in|on) {_LIST}",
    rf"(?:check|cross|delete|mark|remove|strike|take|tick) {_ITEMS} (?:from|off(?: of)?) {_LIST}",
    rf"mark {_ITEMS} (?:as )?(?:bought|complete|completed|done|finished) (?:in|on) {_LIST}",
)
# These stand for something said earlier, which only the LLM knows.
_NOT_ITEMS = frozenset(
    {"it", "that", "this", "them", "these", "those", "something", "an item", "a task", "one"}
)
_SEPARATOR = re.compile(r"\s*,\s*(?:and\s+)?|\s+and\s+", re.IGNORECASE)
_ONE_PRODUCT = re.compile(r"\b(mac|half|salt|fish) and (cheese|half|pepper|chips)\b", re.IGNORECASE)


def _list_args(match: re.Match[str]) -> dict[str, Any]:
    return {"list_name": "shopping" if match["shopping"] else "todo"}


def _items_args(match: re.Match[str]) -> Mapping[str, Any] | None:
    text = match["items"].strip(" ,")
    # "add milk to the shopping list and bread to the to-do list" is more than one request.
    if text.casefold() in _NOT_ITEMS or re.search(r"\blists?\b", text, re.IGNORECASE):
        return None
    if not match["shopping"]:
        return {**_list_args(match), "items": [text]}  # a task may hold a comma or "and"
    whole = _ONE_PRODUCT.sub(r"\1\0\2", text)
    parts = [part.replace("\0", " and ").strip() for part in _SEPARATOR.split(whole)]
    return {**_list_args(match), "items": [part for part in parts if part]}


def _intents() -> tuple[Intent, ...]:
    # The phrases about the whole list come first, so that "everything" is not taken for an item.
    groups: tuple[
        tuple[str, tuple[str, ...], Callable[[re.Match[str]], Mapping[str, Any] | None]], ...
    ] = (
        ("read_list", _READ_PHRASES, _list_args),
        ("delete_from_list", _DELETE_PHRASES, lambda match: {}),
        ("add_to_list", _ADD_PHRASES, _items_args),
        ("tick_off_list", _TICK_PHRASES, _items_args),
    )
    return tuple(
        Intent(tool, re.compile(phrase, re.IGNORECASE), build_args, keep_text=True)
        for tool, phrases, build_args in groups
        for phrase in phrases
    )


def build_plugin(store: ListStore) -> Plugin:
    def add(args: ItemsArgs) -> str:
        spoken = _SPOKEN[args.list_name]
        added = store.add(args.list_name, args.items)
        if not added:
            verb = "is" if len(args.items) == 1 else "are"
            return f"{_upper(_join(args.items))} {verb} already on the {spoken}."
        return f"Added {_join(added)} to the {spoken}."

    def tick(args: ItemsArgs) -> str:
        spoken = _SPOKEN[args.list_name]
        ticked: list[str] = []
        problems: list[str] = []
        for item in args.items:
            found = store.tick(args.list_name, item)
            if len(found) == 1:
                ticked += found
            elif found:
                problems.append(f"Which one do you mean: {' or '.join(found)}?")
            else:
                problems.append(f"I can't find {item} on the {spoken}.")
        if not ticked:
            raise ToolError(" ".join(problems))
        return " ".join([f"Ticked {_join(ticked)} off the {spoken}.", *problems])

    def read(args: ReadListArgs) -> str:
        items = [text for _, text, done in store.items(args.list_name) if not done]
        spoken = _SPOKEN[args.list_name]
        if not items:
            return f"There is nothing left on the {spoken}."
        more = len(items) - _MAX_SPOKEN_ITEMS
        if more > 0:
            items = [*items[:_MAX_SPOKEN_ITEMS], f"{more} more"]
        return f"On the {spoken}: {_join(items)}."

    def delete(args: NoArgs) -> str:
        return _NO_DELETING

    return Plugin(
        name="lists",
        tools=(
            Tool(
                "add_to_list",
                "Add items to the user's shopping list or to-do list.",
                ItemsArgs,
                add,
            ),
            Tool(
                "read_list",
                "Get what is on the user's shopping list or to-do list.",
                ReadListArgs,
                read,
            ),
            Tool(
                "tick_off_list",
                "Tick off items that the user has bought or done.",
                ItemsArgs,
                tick,
            ),
            Tool(
                "delete_from_list",
                "Call this when the user asks to delete items from a list or to clear a list.",
                NoArgs,
                delete,
            ),
        ),
        intents=_intents(),
        panels=tuple(_panel(store, name) for name in _TITLES),
    )


def _upper(text: str) -> str:
    return text[:1].upper() + text[1:]


def _panel(store: ListStore, name: str) -> Panel:
    def read() -> Mapping[str, Any]:
        return {
            "items": [
                {"id": key, "text": text, "done": done} for key, text, done in store.items(name)
            ]
        }

    def add(args: AddItem) -> None:
        store.add(name, [args.text])

    def set_done(args: SetDone) -> None:
        store.set_done(name, args.id, args.done)

    def remove_done(args: RemoveDone) -> None:
        store.remove_done(name, args.ids)

    return Panel(
        name=name,
        title=_TITLES[name],
        kind="list",
        read=read,
        actions={
            "add": PanelAction(AddItem, add),
            "set_done": PanelAction(SetDone, set_done),
            "remove_done": PanelAction(RemoveDone, remove_done),
        },
    )


def create_plugin(context: PluginContext) -> Plugin:
    return build_plugin(ListStore(context.data_dir / "lists.db"))
