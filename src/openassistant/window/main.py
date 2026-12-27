"""The display window for a desktop computer, with one movable panel for each panel it is given.

It is a program of its own. It knows the assistant only through docs/display-protocol.md and must
not import other parts of openassistant.
"""

import json
import signal
import sys
from functools import partial
from pathlib import Path
from typing import Any, cast

from PySide6.QtCore import QByteArray, QSettings, Qt
from PySide6.QtGui import QAction, QCloseEvent, QGuiApplication
from PySide6.QtWidgets import QApplication, QMainWindow

from openassistant.window import style
from openassistant.window.board import Board
from openassistant.window.client import Client
from openassistant.window.grid import COLUMNS, ROWS, Area
from openassistant.window.panels import VIEWS, ClockView, PanelView

_NOT_CONNECTED = "Not connected to the assistant. Start it with: openassistant run --display"
_TITLE_BAR = 32
# Where panels are at first, by kind. A further panel of a kind gets the space that is left.
_PLACES = {
    "clock": [Area(0, 0, 7, 2)],
    "timers": [Area(7, 0, 10, 2)],
    "listening": [Area(0, 2, 4, 4)],
    "conversation": [Area(0, 4, 4, 6)],
    "list": [Area(4, 2, 7, 6), Area(7, 2, 10, 6)],
}


class DisplayWindow(QMainWindow):
    """Panels can be moved, resized and closed. The Panels menu brings them back."""

    def __init__(self, client: Client, layout: Path) -> None:
        super().__init__()
        self._client = client
        self._settings = QSettings(str(layout), QSettings.Format.IniFormat)
        self._places = self._saved_places()
        self.views: dict[str, PanelView] = {}
        self._actions: dict[str, QAction] = {}
        self._connected = False
        self.setWindowTitle("openassistant")
        # On macOS the background goes on behind the title bar.
        self.setWindowFlag(
            Qt.WindowType.ExpandedClientAreaHint | Qt.WindowType.NoTitleBarBackgroundHint
        )
        self.board = Board()
        self.board.changed.connect(lambda name, is_open: self._actions[name].setChecked(is_open))
        self.setCentralWidget(self.board)
        self.board.setFocus()  # not the first field
        self._menu = self.menuBar().addMenu("Panels")
        self._set_size()
        hints = QGuiApplication.styleHints()
        hints.colorSchemeChanged.connect(self._set_colors)
        self._set_colors(hints.colorScheme())
        self.board.tell(_NOT_CONNECTED)
        client.received.connect(self._show_panels)
        client.disconnected.connect(self._show_disconnected)
        client.rejected.connect(self._show_rejected)
        client.poll()

    def _set_size(self) -> None:
        self.setMinimumSize(COLUMNS * 100, ROWS * 100 + _TITLE_BAR)
        space = QGuiApplication.primaryScreen().availableGeometry()
        cell = int(0.85 * min(space.width() / COLUMNS, space.height() / ROWS))
        self.resize(COLUMNS * cell + style.GAP, ROWS * cell + style.GAP + _TITLE_BAR)
        self.restoreGeometry(cast(QByteArray, self._settings.value("window", QByteArray())))

    def _set_colors(self, scheme: Qt.ColorScheme) -> None:
        QApplication.setPalette(style.palette(scheme == Qt.ColorScheme.Dark))
        self.setStyleSheet(style.SHEET)  # again, because it refers to the palette
        for view in self.views.values():
            view.redraw()

    def _saved_places(self) -> dict[str, tuple[Area, bool]]:
        """The area of each panel and whether it was open. Nothing if the file is damaged."""
        try:
            saved = json.loads(str(self._settings.value("panels", "{}")))
            return {
                name: (Area(*(int(edge) for edge in edges)), bool(is_open))
                for name, (edges, is_open) in saved.items()
            }
        except (ValueError, TypeError, AttributeError):
            return {}

    def _show_panels(self, panels: list[dict[str, Any]]) -> None:
        new = [
            panel for panel in panels if panel["name"] not in self.views and panel["kind"] in VIEWS
        ]
        # Those with a saved place first, so that a new panel does not take it.
        for panel in sorted(new, key=lambda panel: panel["name"] not in self._places):
            self._add_panel(panel)
        for panel in panels:
            if view := self.views.get(panel["name"]):
                view.setEnabled(True)
                view.show_data(panel["data"])
        if not self._connected:
            self._connected = True
            self.board.tell("")

    def _add_panel(self, panel: dict[str, Any]) -> None:
        name, kind = panel["name"], panel["kind"]
        view = VIEWS[kind]()
        view.acted.connect(partial(self._client.act, name))
        action = self._menu.addAction(panel["title"])
        action.setCheckable(True)
        action.triggered.connect(lambda is_open: self.board.set_open(name, is_open))
        self._actions[name] = action
        same_kind = sum(isinstance(other, VIEWS[kind]) for other in self.views.values())
        self.views[name] = view
        first = _PLACES[kind][min(same_kind, len(_PLACES[kind]) - 1)]
        area, is_open = self._places.get(name, (first, True))
        self.board.add(name, panel["title"], view, area, is_open)

    def _show_disconnected(self) -> None:
        self._connected = False
        self.board.tell(_NOT_CONNECTED)
        for view in self.views.values():
            view.setEnabled(isinstance(view, ClockView))

    def _show_rejected(self, name: str) -> None:
        self.views[name].forget()
        if self._connected:
            self.board.tell("That did not work.", 5000)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.views:  # else an empty window would replace the saved places
            for name in self.views:
                is_open = name in self.board.areas
                area = self.board.areas[name] if is_open else self.board.closed[name]
                self._places[name] = (area, is_open)
            self._settings.setValue("window", self.saveGeometry())
            self._settings.setValue("panels", json.dumps(self._places))
            self._settings.sync()
        super().closeEvent(event)


def run(url: str, layout: Path) -> int:
    """Show the window until the user closes it or the process is asked to stop."""
    app = QApplication(["openassistant"])
    app.setApplicationDisplayName("openassistant")
    app.setStyle("Fusion")  # the native style ignores parts of the style sheet
    client = Client(url)
    window = DisplayWindow(client, layout)
    for number in (signal.SIGINT, signal.SIGTERM):
        # Python handles signals between two callbacks. The polling client makes sure of those.
        signal.signal(number, lambda *_: window.close())
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(run(sys.argv[1], Path(sys.argv[2])))
