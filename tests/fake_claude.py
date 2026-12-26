"""Stands in for the `claude` program in tests. The last line of a request says what to do."""

import json
import os
import sys
import time
from typing import Any

FAILURES: dict[str, dict[str, Any]] = {
    "401": {"api_error_status": 401},
    "429": {"api_error_status": 429, "api_error": "usage_limit_reached"},
    "529": {"api_error_status": 529},
    "404": {"api_error_status": 404},
    "offline": {"api_error_status": None, "api_error": "connection_failed"},
    "signed out": {"api_error_status": None, "api_error": "no_credential"},
}


def write(event: dict[str, Any]) -> None:
    print(json.dumps(event), flush=True)


def main() -> None:
    options = sys.argv[1:]
    if options == ["auth", "status"]:
        sys.exit(0)
    if options == ["signed-out", "auth", "status"]:
        sys.exit(1)
    start: dict[str, Any] = {"tools": [], "mcp_servers": [], "apiKeySource": "none"}
    if options[0] == "with-tools":
        start["tools"] = ["Bash"]
    if options[0] == "with-servers":
        start["mcp_servers"] = [{"name": "calendar"}]
    if options[0] == "with-key":
        start["apiKeySource"] = "ANTHROPIC_API_KEY"
    for number, line in enumerate(sys.stdin, start=1):
        content = json.loads(line)["message"]["content"]
        request = content.splitlines()[-1]
        if options[0] != "without-start":
            write({"type": "system", "subtype": "init", **start})
        if request == "wait":
            time.sleep(60)
        if request == "stop":
            sys.exit(3)
        if request == "garbage":
            print("not JSON", flush=True)
            continue
        if request in FAILURES:
            failure = {"is_error": True, "result": f"failed: {request}", **FAILURES[request]}
            write({"type": "result", "subtype": "success", **failure})
            continue
        answer = f"{number}: {content}"
        if request == "describe":
            answer = json.dumps(
                {
                    "options": options,
                    "variables": dict(os.environ),
                    "folder": os.getcwd(),
                    "files": os.listdir(),
                }
            )
        write({"type": "assistant", "message": {"content": []}})
        write({"type": "result", "subtype": "success", "is_error": False, "result": answer})
        write({"type": "rate_limit_event"})


main()
