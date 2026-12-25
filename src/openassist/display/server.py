"""Gives the panels to displays, which are other programs, as JSON over HTTP.

The protocol is described in docs/display-protocol.md. Only programs on this computer can connect.
"""

import json
import logging
import threading
from collections.abc import Mapping, Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from pydantic import ValidationError

from openassist.contracts import Panel, ToolError

logger = logging.getLogger(__name__)

_HOST = "127.0.0.1"
_MAX_BODY = 20_000


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int, panels: Sequence[Panel]) -> None:
        super().__init__((_HOST, port), _Handler)
        self.panels = {panel.name: panel for panel in panels}
        self.failed: set[str] = set()  # reported once, because displays ask twice a second


class _Handler(BaseHTTPRequestHandler):
    server: _Server
    timeout = 5  # seconds for a client that connects and then sends nothing

    def do_GET(self) -> None:
        if not self._is_allowed():
            self._reply(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
        elif self.path != "/panels":
            self._reply(HTTPStatus.NOT_FOUND, {"error": "Not found"})
        else:
            panels = [data for panel in self.server.panels.values() if (data := self._read(panel))]
            self._reply(HTTPStatus.OK, {"panels": panels})

    def do_POST(self) -> None:
        if not self._is_allowed() or self.headers.get_content_type() != "application/json":
            self._reply(HTTPStatus.FORBIDDEN, {"error": "Forbidden"})
            return
        parts = self.path.split("/")
        panel = self.server.panels.get(parts[2]) if len(parts) == 4 else None
        action = panel.actions.get(parts[3]) if panel and parts[1] == "panels" else None
        if action is None:
            self._reply(HTTPStatus.NOT_FOUND, {"error": "Not found"})
            return
        length = self.headers.get("Content-Length", "")
        if not length.isdecimal() or int(length) > _MAX_BODY:
            self._reply(HTTPStatus.BAD_REQUEST, {"error": "The body is missing or too long"})
            return
        try:
            action.handler(action.args_model.model_validate_json(self.rfile.read(int(length))))
        except (ValidationError, ToolError) as error:
            self._reply(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        except Exception:
            logger.exception("The action %s failed", self.path)
            self._reply(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "Something went wrong"})
        else:
            self._reply(HTTPStatus.OK, {})

    def _is_allowed(self) -> bool:
        """Keep web pages out. A browser sends Origin, or the name of the site as the host."""
        port = self.server.server_port
        hosts = (f"{_HOST}:{port}", f"localhost:{port}")
        return self.headers.get("Host") in hosts and "Origin" not in self.headers

    def _read(self, panel: Panel) -> Mapping[str, Any] | None:
        try:
            data = panel.read()
        except Exception:
            if panel.name not in self.server.failed:
                self.server.failed.add(panel.name)
                logger.exception("Could not read panel %s", panel.name)
            return None
        return {"name": panel.name, "title": panel.title, "kind": panel.kind, "data": data}

    def _reply(self, status: HTTPStatus, content: Mapping[str, Any]) -> None:
        body = json.dumps(content).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        return None  # by default every request is printed


class DisplayServer:
    """Serves panels from its own thread until it is closed. Raises OSError if the port is taken."""

    def __init__(self, panels: Sequence[Panel], port: int) -> None:
        self._server = _Server(port, panels)
        self.url = f"http://{_HOST}:{self._server.server_port}"
        self._thread = threading.Thread(
            target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True
        )
        self._thread.start()

    def close(self) -> None:
        self._server.shutdown()
        self._server.server_close()
        self._thread.join()
