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

from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPalette  # noqa: E402
from PySide6.QtTest import QTest  # noqa: E402
from PySide6.QtWidgets import QApplication, QDockWidget, QLabel  # noqa: E402

from openassist.window import style  # noqa: E402
from openassist.window.client import Client  # noqa: E402
from openassist.window.main import DisplayWindow  # noqa: E402
from openassist.window.panels import (  # noqa: E402
    ClockView,
    ConversationView,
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
        self._reply(200, {"panels": self.server.panels})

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


def dock(window: DisplayWindow, name: str) -> QDockWidget:
    found = window.findChild(QDockWidget, name)
    assert isinstance(found, QDockWidget)
    return found


def test_one_panel_of_each_kind_and_unknown_kinds_are_left_out(harness: Harness) -> None:
    window = harness.connected()

    assert {name: type(view) for name, view in window.views.items()} == {
        "time": ClockView,
        "shopping": ListPanelView,
        "timers": TimersView,
        "talk": ConversationView,
    }
    titles = {found.windowTitle() for found in window.findChildren(QDockWidget)}
    assert titles == {"Time", "Shopping", "Timers", "Talk"}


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
    assert window.statusBar().currentMessage() == "That did not work."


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


@pytest.mark.parametrize("dark", [False, True], ids=["light", "dark"])
def test_text_is_readable(app: QApplication, dark: bool) -> None:
    colors = style.palette(dark)
    role = QPalette.ColorRole

    for text in (role.Text, role.PlaceholderText):
        for background in (role.Base, role.AlternateBase):
            low, high = sorted(luminance(colors.color(part)) for part in (text, background))
            assert (high + 0.05) / (low + 0.05) >= 4.5, (text, background)


def test_stopped_server_and_reconnect(harness: Harness) -> None:
    window = harness.connected()
    status = window.statusBar()

    harness.server.stop()
    wait_until(lambda: status.currentMessage().startswith("Not connected"))
    assert not window.views["shopping"].isEnabled()
    assert window.views["time"].isEnabled()

    harness.restart()
    wait_until(lambda: window.views["shopping"].isEnabled())
    assert not status.currentMessage()


def test_layout_is_restored(harness: Harness) -> None:
    window = harness.connected()
    QApplication.processEvents()
    dock(window, "shopping").setFloating(True)
    dock(window, "timers").close()
    window.close()

    reopened = harness.connected()
    wait_until(lambda: dock(reopened, "shopping").isFloating())

    assert dock(reopened, "timers").isHidden()
    assert not dock(reopened, "talk").isHidden()
    assert not dock(reopened, "talk").isFloating()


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


def test_window_imports_nothing_else_of_openassist() -> None:
    code = (
        "import sys, openassist.window.main\n"
        "print(sorted(name for name in sys.modules if name.startswith('openassist.')"
        " and name.split('.')[1] != 'window'))"
    )

    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=10
    )

    assert result.stdout.strip() == "[]"
