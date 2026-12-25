"""The display window for a desktop computer, with one movable panel for each panel it is given.

It is a program of its own. It knows the assistant only through docs/display-protocol.md and must
not import other parts of openassist.
"""

import signal
import sys
from functools import partial
from pathlib import Path
from typing import Any, cast

from PySide6.QtCore import QByteArray, QSettings, Qt, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import QApplication, QDockWidget, QMainWindow

from openassist.window.client import Client
from openassist.window.panels import VIEWS, ClockView, PanelView

_NOT_CONNECTED = "Not connected to the assistant. Start it with: openassist run --display"
_AREAS = {
    "clock": Qt.DockWidgetArea.LeftDockWidgetArea,
    "timers": Qt.DockWidgetArea.LeftDockWidgetArea,
    "list": Qt.DockWidgetArea.RightDockWidgetArea,
    "conversation": Qt.DockWidgetArea.BottomDockWidgetArea,
}


class DisplayWindow(QMainWindow):
    """Panels can be moved, floated, stacked and closed. The Panels menu brings them back."""

    def __init__(self, client: Client, layout: Path) -> None:
        super().__init__()
        self._client = client
        self._settings = QSettings(str(layout), QSettings.Format.IniFormat)
        self.views: dict[str, PanelView] = {}
        self.setWindowTitle("openassist")
        self.setDockNestingEnabled(True)
        self.resize(900, 640)
        self._menu = self.menuBar().addMenu("Panels")
        self.statusBar().showMessage(_NOT_CONNECTED)
        client.received.connect(self._show_panels)
        client.disconnected.connect(self._show_disconnected)
        client.rejected.connect(self._show_rejected)
        client.poll()

    def _show_panels(self, panels: list[dict[str, Any]]) -> None:
        first = not self.views
        for panel in panels:
            if panel["name"] not in self.views and panel["kind"] in VIEWS:
                self._add_panel(panel)
        if first and self.views:
            # Qt shows new panels in the next round of events. Restoring earlier would show those
            # that the user has closed.
            QTimer.singleShot(0, self._restore_layout)
        for panel in panels:
            if view := self.views.get(panel["name"]):
                view.setEnabled(True)
                view.show_data(panel["data"])
        if self.statusBar().currentMessage() == _NOT_CONNECTED:
            self.statusBar().clearMessage()

    def _restore_layout(self) -> None:
        self.restoreGeometry(self._saved("geometry"))
        self.restoreState(self._saved("layout"))

    def _saved(self, key: str) -> QByteArray:
        return cast(QByteArray, self._settings.value(key, QByteArray()))

    def _add_panel(self, panel: dict[str, Any]) -> None:
        name = panel["name"]
        view = VIEWS[panel["kind"]]()
        view.acted.connect(partial(self._client.act, name))
        dock = QDockWidget(panel["title"], self)
        dock.setObjectName(name)  # the saved layout refers to it
        # Otherwise macOS hides floating panels while another program is in front.
        dock.setAttribute(Qt.WidgetAttribute.WA_MacAlwaysShowToolWindow)
        dock.setWidget(view)
        self.addDockWidget(_AREAS[panel["kind"]], dock)
        self._menu.addAction(dock.toggleViewAction())
        self.views[name] = view

    def _show_disconnected(self) -> None:
        self.statusBar().showMessage(_NOT_CONNECTED)
        for view in self.views.values():
            view.setEnabled(isinstance(view, ClockView))

    def _show_rejected(self, name: str) -> None:
        self.views[name].forget()
        self.statusBar().showMessage("That did not work.", 5000)

    def closeEvent(self, event: QCloseEvent) -> None:
        if self.views:  # else an empty window would replace the saved layout
            self._settings.setValue("geometry", self.saveGeometry())
            self._settings.setValue("layout", self.saveState())
            self._settings.sync()
        super().closeEvent(event)


def run(url: str, layout: Path) -> int:
    """Show the window until the user closes it or the process is asked to stop."""
    app = QApplication(["openassist"])
    app.setApplicationDisplayName("openassist")
    client = Client(url)
    window = DisplayWindow(client, layout)
    for number in (signal.SIGINT, signal.SIGTERM):
        # Python handles signals between two callbacks. The polling client makes sure of those.
        signal.signal(number, lambda *_: window.close())
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(run(sys.argv[1], Path(sys.argv[2])))
