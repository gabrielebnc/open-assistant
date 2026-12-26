import json
import os
import re
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

os.environ["QT_QPA_PLATFORM"] = "offscreen"
pytest.importorskip("PySide6")

from PySide6.QtCore import QPoint, QRect, QSettings, Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPalette  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from openassistant.window import style  # noqa: E402
from openassistant.window.board import Card  # noqa: E402
from openassistant.window.client import Client  # noqa: E402
from openassistant.window.grid import Area, Areas  # noqa: E402
from openassistant.window.main import DisplayWindow  # noqa: E402
from openassistant.window.panels import (  # noqa: E402
    ClockView,
    ConversationView,
    ListeningView,
    ListPanelView,
    TimersView,
)

Post = tuple[str, dict[str, Any]]
CHECKED = Qt.CheckState.Checked
UNCHECKED = Qt.CheckState.Unchecked


def panel(name: str, kind: str, data: dict[str, Any]) -> dict[str, Any]:
    return {"name": name, "title": name.title(), "kind": kind, "data": data}


def shopping(*items: tuple[str, bool]) -> dict[str, Any]:
    rows = [{"id": number, "text": text, "done": done} for number, (text, done) in enumerate(items)]
    return panel("shopping", "list", {"items": rows})


def listening(is_on: bool) -> dict[str, Any]:
    return panel("listening", "listening", {"listening": is_on, "wake_word": "Hey Jarvis"})


def all_panels() -> list[dict[str, Any]]:
    return [
        panel("time", "clock", {"now": "2026-12-25T18:30:00+01:00"}),
        shopping(("milk", False), ("eggs", True)),
        panel("timers", "timers", {"timers": []}),
        panel("talk", "conversation", {"messages": []}),
        panel("weather", "forecast", {}),
    ]


class FakeServer(ThreadingHTTPServer):
    """Serves the panels that the test sets, and records what is posted."""

    def __init__(self, port: int = 0) -> None:
        super().__init__(("127.0.0.1", port), FakeHandler)
        self.panels = all_panels()
        self.posts: list[Post] = []
        self.status = 200
        self.version: int | None = None  # with a number, a display can wait for a change
        self._thread = threading.Thread(target=self.serve_forever, args=(0.01,), daemon=True)
        self._thread.start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_port}"

    def stop(self) -> None:
        self.shutdown()
        self.server_close()


class FakeHandler(BaseHTTPRequestHandler):
    server: FakeServer

    def do_GET(self) -> None:
        end = time.monotonic() + 0.5
        while self.path == f"/panels?version={self.server.version}" and time.monotonic() < end:
            time.sleep(0.005)
        version = self.server.version
        content = {} if version is None else {"version": version}
        self._reply(200, {**content, "panels": self.server.panels})

    def do_POST(self) -> None:
        body = self.rfile.read(int(self.headers["Content-Length"]))
        self.server.posts.append((self.path, json.loads(body)))
        self._reply(self.server.status, {})

    def _reply(self, status: int, content: dict[str, Any]) -> None:
        body = json.dumps(content).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        pass


def wait_until(condition: Callable[[], object]) -> None:
    end = time.monotonic() + 3
    while not condition():
        assert time.monotonic() < end, "the condition did not hold in time"
        QApplication.processEvents()
        time.sleep(0.01)


class Harness:
    def __init__(self, layout: Path) -> None:
        self.layout = layout
        self.server = FakeServer()
        self.opened: list[tuple[Client, DisplayWindow]] = []

    def open(self) -> DisplayWindow:
        client = Client(self.server.url)
        window = DisplayWindow(client, self.layout)
        self.opened.append((client, window))
        window.show()
        return window

    def connected(self) -> DisplayWindow:
        window = self.open()
        wait_until(lambda: window.views)
        return window

    def restart(self) -> None:
        self.server = FakeServer(self.server.server_port)

    def close(self) -> None:
        for client, window in self.opened:
            client._timer.stop()
            window.close()
            window.deleteLater()
        QApplication.processEvents()
        self.server.stop()


@pytest.fixture(scope="module")
def app() -> QApplication:
    existing = QApplication.instance()
    return existing if isinstance(existing, QApplication) else QApplication(["test"])


@pytest.fixture
def harness(app: QApplication, tmp_path: Path) -> Iterator[Harness]:
    harness = Harness(tmp_path / "layout.ini")
    yield harness
    harness.close()


def list_view(window: DisplayWindow) -> ListPanelView:
    view = window.views["shopping"]
    assert isinstance(view, ListPanelView)
    return view


def grid_panels() -> list[dict[str, Any]]:
    todo = panel("todo", "list", {"items": []})
    return [*all_panels(), todo, listening(False)]


FIRST = {
    "time": Area(0, 0, 7, 2),
    "timers": Area(7, 0, 10, 2),
    "listening": Area(0, 2, 4, 4),
    "talk": Area(0, 4, 4, 6),
    "shopping": Area(4, 2, 7, 6),
    "todo": Area(7, 2, 10, 6),
}
TITLE = QPoint(60, 25)


def on_grid(harness: Harness) -> DisplayWindow:
    harness.server.panels = grid_panels()
    window = harness.connected()
    QApplication.processEvents()
    return window


def drag(card: Card, start: QPoint, by: QPoint, release: bool = True) -> None:
    origin = card.mapToGlobal(start)
    QTest.mousePress(card, Qt.MouseButton.LeftButton, pos=start)
    for step in range(1, 5):
        QTest.mouseMove(card, card.mapFromGlobal(origin + by * step / 4))
    if release:
        QTest.mouseRelease(card, Qt.MouseButton.LeftButton, pos=card.mapFromGlobal(origin + by))


def assert_no_overlap(areas: Areas) -> None:
    found = list(areas.values())
    for number, area in enumerate(found):
        assert area.fits((2, 1)), area
        assert not any(area.overlaps(other) for other in found[number + 1 :]), areas


def test_one_panel_of_each_kind_and_unknown_kinds_are_left_out(harness: Harness) -> None:
    window = harness.connected()

    assert {name: type(view) for name, view in window.views.items()} == {
        "time": ClockView,
        "shopping": ListPanelView,
        "timers": TimersView,
        "talk": ConversationView,
    }
    titles = {name: card.findChild(QLabel, "title") for name, card in window.board.cards.items()}
    assert {name: label.text() for name, label in titles.items() if label} == {
        "time": "Time",
        "shopping": "Shopping",
        "timers": "Timers",
        "talk": "Talk",
    }


def test_list_shows_text_and_tick(harness: Harness) -> None:
    view = list_view(harness.connected())

    rows = [view.items.item(row) for row in range(view.items.count())]
    assert [(row.text(), row.checkState()) for row in rows] == [
        ("Milk", UNCHECKED),
        ("Eggs", CHECKED),
    ]


def test_list_actions_are_posted(harness: Harness) -> None:
    view = list_view(harness.connected())
    posts = harness.server.posts

    view.items.item(0).setCheckState(CHECKED)
    wait_until(lambda: len(posts) == 1)
    view.entry.setText(" bread ")
    QTest.keyClick(view.entry, Qt.Key.Key_Return)
    wait_until(lambda: len(posts) == 2)
    view.remove.click()
    wait_until(lambda: len(posts) == 3)

    assert posts == [
        ("/panels/shopping/set_done", {"id": 0, "done": True}),
        ("/panels/shopping/add", {"text": "bread"}),
        ("/panels/shopping/remove_done", {"ids": [1]}),
    ]
    assert view.entry.text() == ""


def test_blank_text_posts_nothing_and_button_needs_ticked_items(harness: Harness) -> None:
    harness.server.panels = [shopping(("milk", False))]
    view = list_view(harness.connected())

    assert view.remove.isHidden()
    view.entry.setText("   ")
    QTest.keyClick(view.entry, Qt.Key.Key_Return)
    view.entry.setText("tea")
    QTest.keyClick(view.entry, Qt.Key.Key_Return)
    wait_until(lambda: harness.server.posts)

    assert harness.server.posts == [("/panels/shopping/add", {"text": "tea"})]
    view.show_data(shopping(("milk", True))["data"])
    assert not view.remove.isHidden()


def test_refused_action_redraws_the_row(harness: Harness) -> None:
    window = harness.connected()
    view = list_view(window)
    harness.server.status = 400

    view.items.item(0).setCheckState(CHECKED)
    wait_until(lambda: view.items.item(0).checkState() == UNCHECKED)

    assert harness.server.posts == [("/panels/shopping/set_done", {"id": 0, "done": True})]
    assert not window.board.message.isHidden()
    assert window.board.message.text() == "That did not work."


@pytest.mark.parametrize(
    ("timers", "shown"),
    [
        ([{"label": "pasta", "seconds": 4000, "seconds_left": 3725}], [("Pasta", "1:02:05")]),
        ([{"label": "", "seconds": 90, "seconds_left": 65}], [("Timer", "1:05")]),
        ([], []),
    ],
)
def test_timers(
    harness: Harness, timers: list[dict[str, Any]], shown: list[tuple[str, str]]
) -> None:
    harness.server.panels = [panel("timers", "timers", {"timers": timers})]
    view = harness.connected().views["timers"]

    assert isinstance(view, TimersView)
    model = view.rows.model()
    rows = [
        tuple(model.index(row, column).data() for column in range(2))
        for row in range(view.rows.topLevelItemCount())
    ]
    assert rows == shown
    assert view.rows.isHidden() == (not shown)
    assert view.empty.isHidden() == bool(shown)


def test_conversation_is_plain_text(harness: Harness) -> None:
    messages = [
        {"speaker": "user", "text": "<b>hi</b>"},
        {"speaker": "assistant", "text": "Hello."},
    ]
    harness.server.panels = [panel("talk", "conversation", {"messages": messages})]
    view = harness.connected().views["talk"]

    assert isinstance(view, ConversationView)
    assert view.text.toPlainText() == "<b>hi</b>\nHello."
    document = view.text.document()
    colors = [
        document.findBlockByNumber(number).begin().fragment().charFormat().foreground().color()
        for number in range(2)
    ]
    assert colors[0] != colors[1]


def test_conversation_stays_at_the_last_message(app: QApplication) -> None:
    view = ConversationView()
    view.resize(200, 150)
    view.show()
    messages = [{"speaker": "user", "text": f"message {number}"} for number in range(30)]

    view.show_data({"messages": messages})
    bar = view.text.verticalScrollBar()
    wait_until(lambda: bar.maximum() > 0 and bar.value() == bar.maximum())

    before = bar.maximum()
    view.resize(200, 100)
    wait_until(lambda: bar.maximum() > before)
    assert bar.value() == bar.maximum()
    view.close()


def clock_text_sizes(width: int, height: int) -> list[int]:
    """The pixel sizes of time and date, after checking that both fit in the view."""
    view = ClockView()
    view.resize(width, height)
    view.show()
    QApplication.processEvents()
    assert (view.width(), view.height()) == (width, height)
    sizes = []
    for label in view.findChildren(QLabel):
        found = re.search(r"font-size: (\d+)px", label.styleSheet())
        assert found
        font = QFont(label.font())
        font.setPixelSize(int(found[1]))
        if "font-weight: 500" in label.styleSheet():
            font.setWeight(QFont.Weight.Medium)
        assert QFontMetrics(font).horizontalAdvance(label.text()) <= width
        sizes.append(int(found[1]))
    view.close()
    return sizes


def test_clock_text_fits_and_grows_with_the_view(app: QApplication) -> None:
    small_time, _ = clock_text_sizes(160, 60)
    large_time, _ = clock_text_sizes(600, 300)

    assert large_time > small_time


def luminance(color: QColor) -> float:
    """The relative luminance of WCAG 2."""
    red, green, blue = (
        part / 12.92 if part <= 0.04045 else ((part + 0.055) / 1.055) ** 2.4
        for part in (color.redF(), color.greenF(), color.blueF())
    )
    return 0.2126 * red + 0.7152 * green + 0.0722 * blue


def contrast(colors: QPalette, one: QPalette.ColorRole, other: QPalette.ColorRole) -> float:
    low, high = sorted(luminance(colors.color(role)) for role in (one, other))
    return (high + 0.05) / (low + 0.05)


@pytest.mark.parametrize("dark", [False, True], ids=["light", "dark"])
def test_text_is_readable(app: QApplication, dark: bool) -> None:
    colors = style.palette(dark)
    role = QPalette.ColorRole

    for text in (role.Text, role.PlaceholderText):
        for background in (role.Base, role.AlternateBase):
            assert contrast(colors, text, background) >= 4.5, (text, background)
    assert contrast(colors, role.Base, role.Accent) >= 4.5  # a panel that is lit


def test_stopped_server_and_reconnect(harness: Harness) -> None:
    window = harness.connected()
    message = window.board.message
    assert message.isHidden()

    harness.server.stop()
    wait_until(lambda: message.text().startswith("Not connected"))
    assert not message.isHidden()
    assert not window.views["shopping"].isEnabled()
    assert window.views["time"].isEnabled()

    harness.restart()
    wait_until(lambda: window.views["shopping"].isEnabled())
    assert message.isHidden()


def background(window: DisplayWindow, name: str) -> QColor:
    """The colour of a panel near its upper edge, where it shows nothing else."""
    card = window.board.cards[name]
    point = card.mapTo(window, QPoint(card.width() // 2, 12))
    return window.grab().toImage().pixelColor(point)


def listening_view(window: DisplayWindow) -> ListeningView:
    view = window.views["listening"]
    assert isinstance(view, ListeningView)
    return view


def test_listening_panel_lights_up_without_waiting_for_the_timer(harness: Harness) -> None:
    harness.server.version = 1
    window = on_grid(harness)
    view = listening_view(window)
    colors = window.palette()
    harness.opened[0][0]._timer.stop()
    assert (view.is_lit, view.text) == (False, "Say “Hey Jarvis”")
    assert background(window, "listening") == colors.color(QPalette.ColorRole.Base)

    def send(version: int, is_on: bool) -> None:
        harness.server.panels = [*grid_panels()[:-1], listening(is_on)]
        harness.server.version = version
        wait_until(lambda: view.is_lit == is_on)

    for version, is_on in ((2, True), (3, False), (4, True)):
        send(version, is_on)
        role = QPalette.ColorRole.Accent if is_on else QPalette.ColorRole.Base
        assert background(window, "listening") == colors.color(role)
        assert background(window, "talk") == colors.color(QPalette.ColorRole.Base)

    assert view.text == "Listening"


def test_listening_panel_is_dark_without_a_connection(harness: Harness) -> None:
    harness.server.panels = [listening(True)]
    window = harness.connected()
    view = listening_view(window)
    assert view.is_lit

    harness.server.stop()
    wait_until(lambda: not view.is_lit)
    assert view.text == ""
    assert background(window, "listening") == window.palette().color(QPalette.ColorRole.Base)

    harness.restart()
    harness.server.panels = [listening(True)]
    wait_until(lambda: view.is_lit)


@pytest.mark.parametrize("word", ["Hey Jarvis", "Hey Mycroft"])
def test_listening_text_fits_in_the_smallest_panel(harness: Harness, word: str) -> None:
    layout = {"listening": [[0, 0, 2, 1], True]}
    save_layout(harness, json.dumps(layout))
    data = {"listening": False, "wake_word": word}
    harness.server.panels = [panel("listening", "listening", data)]
    window = harness.connected()
    window.resize(window.minimumSize())
    QApplication.processEvents()
    view = listening_view(window)

    font = QFont(view.font())
    font.setPixelSize(15)
    assert window.board.areas == {"listening": Area(0, 0, 2, 1)}
    assert QFontMetrics(font).horizontalAdvance(view.text) <= view.width()
    assert view.height() >= 4 * 15 - 6  # the wave, a space and the text


def save_layout(harness: Harness, saved: str) -> None:
    settings = QSettings(str(harness.layout), QSettings.Format.IniFormat)
    settings.setValue("panels", saved)
    settings.sync()


@pytest.mark.parametrize(
    ("saved", "expected"),
    [
        ({name: area for name, area in FIRST.items() if name != "listening"}, FIRST),
        (
            {
                "time": Area(0, 0, 4, 2),
                "timers": Area(0, 2, 4, 4),
                "talk": Area(0, 4, 4, 6),
                "shopping": Area(4, 0, 7, 6),
                "todo": Area(7, 0, 10, 6),
            },
            {
                "time": Area(0, 0, 4, 2),
                "timers": Area(0, 2, 4, 4),
                "talk": Area(0, 4, 4, 6),
                "shopping": Area(4, 0, 7, 3),
                "listening": Area(4, 3, 7, 6),
                "todo": Area(7, 0, 10, 6),
            },
        ),
    ],
    ids=["free space", "full grid"],
)
def test_new_panel_joins_a_saved_layout(
    harness: Harness, saved: dict[str, Area], expected: dict[str, Area]
) -> None:
    save_layout(harness, json.dumps({name: (area, True) for name, area in saved.items()}))

    assert on_grid(harness).board.areas == expected


def test_first_layout_is_made_of_square_cells(harness: Harness) -> None:
    window = on_grid(harness)
    board = window.board

    assert board.areas == FIRST
    for size in (None, (1300, 700), (1000, 900)):
        if size:
            window.resize(*size)
            QApplication.processEvents()
            assert (window.width(), window.height()) == size
        cell = board._cell()
        rectangles: list[QRect] = []
        for name, area in board.areas.items():
            found = board.cards[name].geometry()
            assert (found.width(), found.height()) == (area.width * cell, area.height * cell)
            assert not any(found.intersects(other) for other in rectangles)
            assert board.rect().contains(found)
            rectangles.append(found)


def test_dragging_a_title_onto_another_panel_swaps_them(harness: Harness) -> None:
    board = on_grid(harness).board

    drag(board.cards["shopping"], TITLE, QPoint(board._cell() // 3, 0))
    assert board.areas == FIRST
    drag(board.cards["shopping"], TITLE, QPoint(3 * board._cell(), 0))

    assert board.areas == {**FIRST, "shopping": FIRST["todo"], "todo": FIRST["shopping"]}
    assert board.cards["shopping"].geometry() == board._rectangle(FIRST["todo"])


def test_time_is_dragged_at_its_middle(harness: Harness) -> None:
    board = on_grid(harness).board
    card = board.cards["time"]
    middle = card.rect().center()
    assert card.childAt(middle) is None  # the pointer reaches the card itself

    drag(card, middle, QPoint(4 * board._cell(), 0))

    assert board.areas == {**FIRST, "time": FIRST["timers"], "timers": FIRST["time"]}


@pytest.mark.parametrize("from_border", [6, 2], ids=["in the card", "in the margin"])
def test_dragging_the_right_edge_resizes(harness: Harness, from_border: int) -> None:
    board = on_grid(harness).board
    card = board.cards["time"]

    drag(card, QPoint(card.width() - from_border, card.height() // 2), QPoint(board._cell(), 0))

    assert board.areas == {**FIRST, "time": Area(0, 0, 8, 2), "timers": Area(8, 0, 10, 2)}
    assert card.geometry() == board._rectangle(Area(0, 0, 8, 2))


def test_dragging_a_corner_resizes_both_ways(harness: Harness) -> None:
    board = on_grid(harness).board
    card = board.cards["timers"]
    cell = board._cell()

    drag(card, QPoint(6, card.height() - 6), QPoint(-cell, cell))

    assert board.areas == {
        **FIRST,
        "timers": Area(6, 0, 10, 3),
        "time": Area(0, 0, 6, 2),
        "shopping": Area(4, 3, 7, 6),
        "todo": Area(7, 3, 10, 6),
    }


@pytest.mark.parametrize("name", ["shopping", "time"], ids=["moving", "resizing"])
def test_areas_change_only_on_release(harness: Harness, name: str) -> None:
    board = on_grid(harness).board
    card = board.cards[name]
    moving = name == "shopping"
    start = TITLE if moving else QPoint(card.width() - 6, card.height() // 2)
    by = QPoint((3 if moving else 1) * board._cell(), 0)
    origin = card.mapToGlobal(start)

    drag(card, start, by, release=False)
    assert board.areas == FIRST
    assert board._target is not None

    QTest.mouseRelease(card, Qt.MouseButton.LeftButton, pos=card.mapFromGlobal(origin + by))
    assert board.areas != FIRST
    assert board._target is None


def test_clicks_in_a_panel_move_nothing(harness: Harness) -> None:
    window = on_grid(harness)
    view = list_view(window)
    row = view.items.visualItemRect(view.items.item(0))

    QTest.mouseClick(
        view.items.viewport(), Qt.MouseButton.LeftButton, pos=QPoint(12, row.center().y())
    )
    wait_until(lambda: harness.server.posts)
    QTest.mouseClick(view.entry, Qt.MouseButton.LeftButton)
    QTest.keyClicks(view.entry, "tea")

    assert harness.server.posts == [("/panels/shopping/set_done", {"id": 0, "done": True})]
    assert view.entry.text() == "tea"
    assert window.board.areas == FIRST
    assert window.board._target is None


def test_closed_panel_returns_to_its_place(harness: Harness) -> None:
    window = on_grid(harness)
    board = window.board
    action = window._actions["todo"]
    assert action in window._menu.actions()

    board.cards["todo"].close_button.click()
    assert board.cards["todo"].isHidden()
    assert not action.isChecked()
    assert "todo" not in board.areas

    action.trigger()
    assert not board.cards["todo"].isHidden()
    assert action.isChecked()
    assert board.areas == FIRST


def test_closed_panel_opens_elsewhere_when_its_place_is_taken(harness: Harness) -> None:
    window = on_grid(harness)
    board = window.board

    board.cards["todo"].close_button.click()
    drag(board.cards["shopping"], TITLE, QPoint(3 * board._cell(), 0))
    assert board.areas["shopping"] == FIRST["todo"]
    window._actions["todo"].trigger()

    assert board.areas["todo"] == FIRST["shopping"]
    assert_no_overlap(board.areas)


@pytest.mark.parametrize("late", [False, True], ids=["at once", "sent later"])
def test_layout_is_restored(harness: Harness, late: bool) -> None:
    window = on_grid(harness)
    board = window.board
    drag(board.cards["shopping"], TITLE, QPoint(3 * board._cell(), 0))
    card = board.cards["time"]
    drag(card, QPoint(card.width() - 6, card.height() // 2), QPoint(board._cell(), 0))
    board.cards["talk"].close_button.click()
    saved = dict(board.areas)
    assert saved["timers"] == Area(8, 0, 10, 2)
    window.close()

    if late:
        harness.server.panels = all_panels()  # without todo
    reopened = harness.connected()
    if late:
        harness.server.panels = grid_panels()
        wait_until(lambda: "todo" in reopened.views)

    assert reopened.board.areas == saved
    assert reopened.board.cards["talk"].isHidden()
    assert not reopened._actions["talk"].isChecked()
    reopened._actions["talk"].trigger()
    assert reopened.board.areas == {**saved, "talk": FIRST["talk"]}


@pytest.mark.parametrize(
    "saved",
    [
        "[1, {]",
        '{"time": 3}',
        '{"time": [[20, 0, 24, 2], true], "shopping": [[-3, 0, 30, 30], true]}',
    ],
    ids=["not json", "not areas", "outside the grid"],
)
def test_damaged_layout_opens_all_panels(harness: Harness, saved: str) -> None:
    save_layout(harness, saved)

    board = on_grid(harness).board

    assert set(board.areas) == set(FIRST)
    assert not any(card.isHidden() for card in board.cards.values())
    assert_no_overlap(board.areas)


def test_panels_stay_below_the_title_bar(harness: Harness) -> None:
    window = on_grid(harness)
    window.resize(1400, 700)
    QApplication.processEvents()
    board = window.board
    assert min(card.y() for card in board.cards.values()) < 32

    board.setContentsMargins(0, 32, 0, 0)
    QApplication.processEvents()

    assert min(card.y() for card in board.cards.values()) >= 32


def test_colors_follow_light_and_dark(harness: Harness) -> None:
    window = on_grid(harness)
    board = window.board
    card = board.cards["talk"]
    points = {
        QPalette.ColorRole.Window: board.mapTo(window, QPoint(2, 2)),
        QPalette.ColorRole.Base: card.mapTo(window, QPoint(card.width() // 2, 12)),
    }

    for scheme in (Qt.ColorScheme.Dark, Qt.ColorScheme.Light):
        window._set_colors(scheme)
        image = window.grab().toImage()
        expected = style.palette(scheme == Qt.ColorScheme.Dark)
        for role, point in points.items():
            assert image.pixelColor(point) == expected.color(role), (scheme, role)


def test_window_that_never_connected_writes_no_layout(harness: Harness) -> None:
    harness.server.stop()
    client = Client(harness.server.url)
    failures: list[bool] = []
    client.disconnected.connect(lambda: failures.append(True))
    window = DisplayWindow(client, harness.layout)
    harness.opened.append((client, window))
    wait_until(lambda: failures)

    window.close()

    assert not harness.layout.exists()


def test_window_imports_nothing_else_of_openassistant() -> None:
    code = (
        "import sys, openassistant.window.main\n"
        "print(sorted(name for name in sys.modules if name.startswith('openassistant.')"
        " and name.split('.')[1] != 'window'))"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=10
    )

    assert result.stdout.strip() == "[]"
