"""Talks to the assistant with the protocol in docs/display-protocol.md."""

import json
from typing import Any

from PySide6.QtCore import QObject, QTimer, QUrl, Signal
from PySide6.QtNetwork import QNetworkAccessManager, QNetworkProxy, QNetworkReply, QNetworkRequest

_POLL_MS = 500
_TIMEOUT_MS = 3000


class Client(QObject):
    """Keeps asking for the panels, and sends what the user does in them.

    The assistant answers when something changes, and at least twice a second.
    """

    received = Signal(object)  # the list of panels
    disconnected = Signal()
    rejected = Signal(str)  # the name of the panel whose action failed

    def __init__(self, url: str) -> None:
        super().__init__()
        self._url = url
        self._network = QNetworkAccessManager(self)
        self._network.setProxy(QNetworkProxy(QNetworkProxy.ProxyType.NoProxy))
        self._network.setTransferTimeout(_TIMEOUT_MS)
        self._waiting = False
        self._version: int | None = None  # of the panels received last
        self._timer = QTimer(self)
        self._timer.timeout.connect(self.poll)
        self._timer.start(_POLL_MS)

    def poll(self) -> None:
        if self._waiting:
            return
        self._waiting = True
        query = "" if self._version is None else f"?version={self._version}"
        reply = self._network.get(QNetworkRequest(QUrl(f"{self._url}/panels{query}")))
        reply.finished.connect(lambda: self._on_panels(reply))

    def act(self, panel: str, action: str, arguments: dict[str, Any]) -> None:
        request = QNetworkRequest(QUrl(f"{self._url}/panels/{panel}/{action}"))
        request.setHeader(QNetworkRequest.KnownHeaders.ContentTypeHeader, "application/json")
        reply = self._network.post(request, json.dumps(arguments).encode())
        reply.finished.connect(lambda: self._on_acted(reply, panel))

    def _on_panels(self, reply: QNetworkReply) -> None:
        self._waiting = False
        reply.deleteLater()
        self._version = None  # after a failure, the timer asks again
        if reply.error() != QNetworkReply.NetworkError.NoError:
            self.disconnected.emit()
            return
        try:
            content = json.loads(bytes(reply.readAll().data()))
            panels = content["panels"]
        except (ValueError, KeyError, TypeError):  # another program answers on this port
            self.disconnected.emit()
            return
        self.received.emit(panels)
        self._version = content.get("version")
        if self._version is not None:
            self.poll()

    def _on_acted(self, reply: QNetworkReply, panel: str) -> None:
        reply.deleteLater()
        if reply.error() != QNetworkReply.NetworkError.NoError:
            self.rejected.emit(panel)
        self.poll()
